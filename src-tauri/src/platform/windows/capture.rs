pub use crate::platform::capture_common::{
    encode_frame_jpeg, fit_within, frame_fingerprint, full_screen_rect, resolve_physical_rect,
    resolve_physical_rect_with_origin,
};
use crate::platform::traits::{
    CaptureRect, CapturedFrame, ScreenGrabber, swap_rb_channels_in_place,
};
use windows::Win32::Foundation::{CloseHandle, HWND, LPARAM, POINT, RECT};
use windows::Win32::Graphics::Gdi::{
    BI_RGB, BITMAPINFO, BITMAPINFOHEADER, BitBlt, ClientToScreen, CreateCompatibleBitmap,
    CreateCompatibleDC, DIB_RGB_COLORS, DeleteDC, DeleteObject, GetDC, GetDIBits, GetMonitorInfoW,
    MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromPoint, ReleaseDC, SRCCOPY, SelectObject,
};
use windows::Win32::System::Threading::{
    OpenProcess, PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION, QueryFullProcessImageNameW,
};
use windows::Win32::UI::WindowsAndMessaging::{
    EnumWindows, GetClientRect, GetCursorPos, GetSystemMetrics, GetWindowThreadProcessId, IsIconic,
    IsWindowVisible, SM_CXVIRTUALSCREEN, SM_CYVIRTUALSCREEN, SM_XVIRTUALSCREEN, SM_YVIRTUALSCREEN,
};
use windows::core::{BOOL, PWSTR};

const PARSEC_MIN_CLIENT_WIDTH: i32 = 160;
const PARSEC_MIN_CLIENT_HEIGHT: i32 = 120;

#[derive(Default)]
pub struct WindowsScreenGrabber {
    pub scale_factor: f64,
    pub origin_override: Option<(i32, i32)>,
}

impl WindowsScreenGrabber {
    pub fn with_scale(scale_factor: f64) -> Self {
        Self {
            scale_factor,
            origin_override: None,
        }
    }

    pub fn with_scale_and_origin(scale_factor: f64, origin_override: Option<(i32, i32)>) -> Self {
        Self {
            scale_factor,
            origin_override,
        }
    }

    pub fn virtual_desktop_bounds() -> CaptureRect {
        unsafe {
            let x = GetSystemMetrics(SM_XVIRTUALSCREEN);
            let y = GetSystemMetrics(SM_YVIRTUALSCREEN);
            let w = GetSystemMetrics(SM_CXVIRTUALSCREEN).max(1) as u32;
            let h = GetSystemMetrics(SM_CYVIRTUALSCREEN).max(1) as u32;
            CaptureRect {
                x,
                y,
                width: w,
                height: h,
            }
        }
    }

    /// Physical bounds of the monitor under the mouse pointer (the nearest one when the pointer
    /// is off every monitor). None when the pointer position is not available.
    pub fn cursor_monitor_bounds() -> Option<CaptureRect> {
        unsafe {
            let mut cursor = POINT::default();
            GetCursorPos(&mut cursor).ok()?;
            let monitor = MonitorFromPoint(cursor, MONITOR_DEFAULTTONEAREST);
            if monitor.is_invalid() {
                return None;
            }
            let mut info = MONITORINFO {
                cbSize: std::mem::size_of::<MONITORINFO>() as u32,
                ..Default::default()
            };
            if !GetMonitorInfoW(monitor, &mut info).as_bool() {
                return None;
            }
            let r = info.rcMonitor;
            Some(CaptureRect {
                x: r.left,
                y: r.top,
                width: r.right.saturating_sub(r.left).max(1) as u32,
                height: r.bottom.saturating_sub(r.top).max(1) as u32,
            })
        }
    }

    fn capture_physical_rect(&self, target: CaptureRect) -> Result<CapturedFrame, String> {
        let width = target.width as i32;
        let height = target.height as i32;
        if width <= 0 || height <= 0 {
            return Err("empty capture rectangle".to_string());
        }

        unsafe {
            let screen_dc = GetDC(None);
            if screen_dc.is_invalid() {
                return Err("GetDC(NULL) failed".to_string());
            }
            let mem_dc = CreateCompatibleDC(Some(screen_dc));
            if mem_dc.is_invalid() {
                let _ = ReleaseDC(None, screen_dc);
                return Err("CreateCompatibleDC failed".to_string());
            }
            let bitmap = CreateCompatibleBitmap(screen_dc, width, height);
            if bitmap.is_invalid() {
                let _ = DeleteDC(mem_dc);
                let _ = ReleaseDC(None, screen_dc);
                return Err("CreateCompatibleBitmap failed".to_string());
            }

            let old_obj = SelectObject(mem_dc, bitmap.into());
            let blt_res = BitBlt(
                mem_dc,
                0,
                0,
                width,
                height,
                Some(screen_dc),
                target.x,
                target.y,
                SRCCOPY,
            );

            let mut pixels = vec![0u8; (width as usize) * (height as usize) * 4];
            let mut bi = BITMAPINFO {
                bmiHeader: BITMAPINFOHEADER {
                    biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                    biWidth: width,
                    biHeight: -height, // Top-down scanlines
                    biPlanes: 1,
                    biBitCount: 32,
                    biCompression: BI_RGB.0,
                    ..Default::default()
                },
                ..Default::default()
            };

            let scanlines = GetDIBits(
                mem_dc,
                bitmap,
                0,
                target.height,
                Some(pixels.as_mut_ptr().cast()),
                &mut bi,
                DIB_RGB_COLORS,
            );

            let _ = SelectObject(mem_dc, old_obj);
            let _ = DeleteObject(bitmap.into());
            let _ = DeleteDC(mem_dc);
            let _ = ReleaseDC(None, screen_dc);

            if blt_res.is_err() || scanlines == 0 {
                return Err("BitBlt/GetDIBits screen capture failed".to_string());
            }

            // Convert Win32 BGRA pixels to standard RGBA order with opaque alpha.
            swap_rb_channels_in_place(&mut pixels);
            for px in pixels.as_chunks_mut::<4>().0 {
                px[3] = 255;
            }

            Ok(CapturedFrame {
                width: target.width,
                height: target.height,
                scale_factor: self.scale_factor,
                rgba: pixels,
            })
        }
    }
}

impl ScreenGrabber for WindowsScreenGrabber {
    fn capture_screen(&self, rect: Option<CaptureRect>) -> Result<CapturedFrame, String> {
        let desktop = Self::virtual_desktop_bounds();
        let target = if rect.is_some() {
            resolve_physical_rect_with_origin(
                rect,
                desktop,
                self.origin_override,
                self.scale_factor,
            )
        } else {
            full_screen_rect(Self::cursor_monitor_bounds(), desktop)
        };
        self.capture_physical_rect(target)
    }

    fn capture_parsec_window(&self) -> Result<CapturedFrame, String> {
        let target = parsec_client_rect().ok_or_else(|| {
            "Parsec client window not found. Open a Parsec session or turn off Parsec input in Settings."
                .to_string()
        })?;
        self.capture_physical_rect(target)
    }
}

/// True when an executable path or file name belongs to the Parsec client.
fn is_parsec_client_exe(path: &str) -> bool {
    let name = path.rsplit(['\\', '/']).next().unwrap_or(path).trim();
    name.eq_ignore_ascii_case("parsecd.exe") || name.eq_ignore_ascii_case("parsec.exe")
}

fn process_is_parsec_client(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    unsafe {
        let Ok(handle) = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) else {
            return false;
        };
        let mut buf = [0u16; 1024];
        let mut len = buf.len() as u32;
        let query = QueryFullProcessImageNameW(
            handle,
            PROCESS_NAME_WIN32,
            PWSTR(buf.as_mut_ptr()),
            &mut len,
        );
        let _ = CloseHandle(handle);
        if query.is_err() || len == 0 {
            return false;
        }
        is_parsec_client_exe(&String::from_utf16_lossy(&buf[..len as usize]))
    }
}

/// Visible client area of `hwnd` in physical screen coordinates, clamped to the desktop.
fn window_client_screen_rect(hwnd: HWND, desktop: CaptureRect) -> Option<CaptureRect> {
    unsafe {
        let mut client = RECT::default();
        GetClientRect(hwnd, &mut client).ok()?;
        let width = client.right.saturating_sub(client.left);
        let height = client.bottom.saturating_sub(client.top);
        if width < PARSEC_MIN_CLIENT_WIDTH || height < PARSEC_MIN_CLIENT_HEIGHT {
            return None;
        }
        let mut origin = POINT { x: 0, y: 0 };
        if !ClientToScreen(hwnd, &mut origin).as_bool() {
            return None;
        }
        let left = origin.x.max(desktop.x);
        let top = origin.y.max(desktop.y);
        let desktop_right = desktop.x.saturating_add(desktop.width as i32);
        let desktop_bottom = desktop.y.saturating_add(desktop.height as i32);
        let right = origin.x.saturating_add(width).min(desktop_right);
        let bottom = origin.y.saturating_add(height).min(desktop_bottom);
        if right <= left || bottom <= top {
            return None;
        }
        Some(CaptureRect {
            x: left,
            y: top,
            width: (right - left) as u32,
            height: (bottom - top) as u32,
        })
    }
}

struct ParsecWindowSearch {
    desktop: CaptureRect,
    best: Option<CaptureRect>,
}

unsafe extern "system" fn find_parsec_window_callback(hwnd: HWND, lparam: LPARAM) -> BOOL {
    let search = unsafe { &mut *(lparam.0 as *mut ParsecWindowSearch) };
    unsafe {
        if !IsWindowVisible(hwnd).as_bool() || IsIconic(hwnd).as_bool() {
            return BOOL(1);
        }
        let mut pid = 0u32;
        GetWindowThreadProcessId(hwnd, Some(&mut pid));
        if !process_is_parsec_client(pid) {
            return BOOL(1);
        }
        let Some(rect) = window_client_screen_rect(hwnd, search.desktop) else {
            return BOOL(1);
        };
        let area = |r: &CaptureRect| u64::from(r.width) * u64::from(r.height);
        if search
            .best
            .as_ref()
            .is_none_or(|best| area(&rect) > area(best))
        {
            search.best = Some(rect);
        }
    }
    BOOL(1)
}

/// Largest visible Parsec client window's client area in physical screen coordinates.
pub fn parsec_client_rect() -> Option<CaptureRect> {
    let mut search = ParsecWindowSearch {
        desktop: WindowsScreenGrabber::virtual_desktop_bounds(),
        best: None,
    };
    unsafe {
        let _ = EnumWindows(
            Some(find_parsec_window_callback),
            LPARAM((&mut search as *mut ParsecWindowSearch) as isize),
        );
    }
    search.best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parsec_executable_names_are_recognized() {
        assert!(is_parsec_client_exe(
            r"C:\Users\me\AppData\Local\Parsec\parsecd.exe"
        ));
        assert!(is_parsec_client_exe("parsecd.exe"));
        assert!(is_parsec_client_exe("PARSECD.EXE"));
        assert!(is_parsec_client_exe("parsec.exe"));
        assert!(is_parsec_client_exe(r"D:\Tools\Parsec\Parsec.exe"));
        assert!(!is_parsec_client_exe("explorer.exe"));
        assert!(!is_parsec_client_exe("parsecd.exe.bak"));
    }
}
