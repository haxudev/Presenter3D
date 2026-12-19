using System.Runtime.InteropServices;

namespace PresenterOverlay;

public readonly record struct MonitorBounds(string Name, int Left, int Top, int Width, int Height, bool IsPrimary);

public enum OverlayCorner
{
    BottomRight,
    BottomLeft,
    TopRight,
    TopLeft,
}

/// <summary>
/// Win32 extended-style helpers for transparent, click-through, non-focus-stealing overlays
/// and multi-monitor work-area placement.
/// </summary>
public static class Win32OverlayHelper
{
    public const int GWL_EXSTYLE = -20;
    public const int WS_EX_TRANSPARENT = 0x00000020;
    public const int WS_EX_TOOLWINDOW = 0x00000080;
    public const int WS_EX_NOACTIVATE = 0x08000000;
    public const int WM_MOUSEACTIVATE = 0x0021;
    public const int MA_NOACTIVATE = 3;

    [DllImport("user32.dll", SetLastError = true)]
    private static extern int GetWindowLong(IntPtr hWnd, int nIndex);

    [DllImport("user32.dll", SetLastError = true)]
    private static extern int SetWindowLong(IntPtr hWnd, int nIndex, int dwNewLong);

    [StructLayout(LayoutKind.Sequential)]
    private struct RECT
    {
        public int Left, Top, Right, Bottom;
    }

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Auto)]
    private struct MONITORINFOEX
    {
        public int Size;
        public RECT Monitor;
        public RECT WorkArea;
        public uint Flags;
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 32)]
        public string DeviceName;
    }

    private delegate bool MonitorEnumProc(IntPtr hMonitor, IntPtr hdcMonitor, ref RECT lprcMonitor, IntPtr dwData);

    [DllImport("user32.dll")]
    private static extern bool EnumDisplayMonitors(IntPtr hdc, IntPtr lprcClip, MonitorEnumProc lpfnEnum, IntPtr dwData);

    [DllImport("user32.dll", CharSet = CharSet.Auto)]
    private static extern bool GetMonitorInfo(IntPtr hMonitor, ref MONITORINFOEX lpmi);

    /// <summary>Pure helper computing extended style bits (unit-testable without an HWND).</summary>
    public static int ComputeOverlayExStyle(int currentExStyle, bool clickThrough, bool noActivate = true)
    {
        int style = currentExStyle | WS_EX_TOOLWINDOW;
        style = noActivate ? (style | WS_EX_NOACTIVATE) : (style & ~WS_EX_NOACTIVATE);
        style = clickThrough ? (style | WS_EX_TRANSPARENT) : (style & ~WS_EX_TRANSPARENT);
        return style;
    }

    public static void ApplyOverlayExStyle(IntPtr hwnd, bool clickThrough, bool noActivate = true)
    {
        if (hwnd == IntPtr.Zero) return;
        int cur = GetWindowLong(hwnd, GWL_EXSTYLE);
        int updated = ComputeOverlayExStyle(cur, clickThrough, noActivate);
        SetWindowLong(hwnd, GWL_EXSTYLE, updated);
    }

    /// <summary>Compute DIP top-left placement inside a monitor work area for a chosen corner.</summary>
    public static (double Left, double Top) ComputeCornerPosition(
        MonitorBounds monitor,
        double windowSizeDip,
        OverlayCorner corner,
        double dpiScale = 1.0,
        double marginDip = 20.0)
    {
        double scale = dpiScale > 0.1 ? dpiScale : 1.0;
        double mLeft = monitor.Left / scale;
        double mTop = monitor.Top / scale;
        double mWidth = monitor.Width / scale;
        double mHeight = monitor.Height / scale;

        return corner switch
        {
            OverlayCorner.TopLeft => (mLeft + marginDip, mTop + marginDip),
            OverlayCorner.TopRight => (mLeft + Math.Max(0, mWidth - windowSizeDip - marginDip), mTop + marginDip),
            OverlayCorner.BottomLeft => (mLeft + marginDip, mTop + Math.Max(0, mHeight - windowSizeDip - marginDip)),
            _ => (
                mLeft + Math.Max(0, mWidth - windowSizeDip - marginDip),
                mTop + Math.Max(0, mHeight - windowSizeDip - marginDip)
            ),
        };
    }

    public static IReadOnlyList<MonitorBounds> GetMonitors()
    {
        var list = new List<MonitorBounds>();
        int idx = 1;
        EnumDisplayMonitors(IntPtr.Zero, IntPtr.Zero, (IntPtr hMon, IntPtr _, ref RECT _, IntPtr _) =>
        {
            var info = new MONITORINFOEX { Size = Marshal.SizeOf<MONITORINFOEX>() };
            if (GetMonitorInfo(hMon, ref info))
            {
                bool primary = (info.Flags & 1u) != 0;
                var w = info.WorkArea;
                string label = $"Display {idx}{(primary ? " (Primary)" : "")} ({w.Right - w.Left}x{w.Bottom - w.Top})";
                list.Add(new MonitorBounds(label, w.Left, w.Top, w.Right - w.Left, w.Bottom - w.Top, primary));
                idx++;
            }
            return true;
        }, IntPtr.Zero);
        if (list.Count == 0)
        {
            list.Add(new MonitorBounds("Primary (1920x1080)", 0, 0, 1920, 1080, true));
        }
        return list;
    }
}
