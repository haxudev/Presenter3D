using System.IO;
using System.Text.Json;
using System.Windows;
using System.Windows.Interop;
using System.Windows.Media;
using Microsoft.Web.WebView2.Core;

namespace PresenterOverlay;

public partial class MainWindow : Window
{
    private IntPtr _hwnd = IntPtr.Zero;
    private bool _clickThrough = true;
    private bool _webViewReady;

    public event Action<string>? StatusChanged;
    public event Action<int, double>? TelemetryUpdated;

    public MainWindow()
    {
        InitializeComponent();
        Loaded += OnLoaded;
    }

    protected override void OnSourceInitialized(EventArgs e)
    {
        base.OnSourceInitialized(e);
        _hwnd = new WindowInteropHelper(this).Handle;
        Win32OverlayHelper.ApplyOverlayExStyle(_hwnd, clickThrough: _clickThrough, noActivate: true);
        HwndSource.FromHwnd(_hwnd)?.AddHook(WndProc);
    }

    private IntPtr WndProc(IntPtr hwnd, int msg, IntPtr wParam, IntPtr lParam, ref bool handled)
    {
        if (msg == Win32OverlayHelper.WM_MOUSEACTIVATE)
        {
            handled = true;
            return new IntPtr(Win32OverlayHelper.MA_NOACTIVATE);
        }
        return IntPtr.Zero;
    }

    private async void OnLoaded(object sender, RoutedEventArgs e)
    {
        try
        {
            WebView.DefaultBackgroundColor = System.Drawing.Color.Transparent;
            var userData = Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                "Presenter3D",
                "OverlayWebView2");
            var env = await CoreWebView2Environment.CreateAsync(null, userData);
            await WebView.EnsureCoreWebView2Async(env);

            var wwwroot = Path.Combine(AppContext.BaseDirectory, "wwwroot");
            WebView.CoreWebView2.SetVirtualHostNameToFolderMapping(
                "presenter.local",
                wwwroot,
                CoreWebView2HostResourceAccessKind.Allow);

            WebView.CoreWebView2.Settings.IsStatusBarEnabled = false;
            WebView.CoreWebView2.Settings.AreDefaultContextMenusEnabled = false;
            WebView.CoreWebView2.WebMessageReceived += OnWebMessageReceived;
            WebView.CoreWebView2.Navigate("https://presenter.local/index.html");
            _webViewReady = true;
            StatusChanged?.Invoke("Overlay WebView2 initialized (transparent, non-activating).");
        }
        catch (Exception ex)
        {
            StatusChanged?.Invoke($"WebView2 initialization failed: {ex.Message}");
        }
    }

    private void OnWebMessageReceived(object? sender, CoreWebView2WebMessageReceivedEventArgs e)
    {
        try
        {
            using var doc = JsonDocument.Parse(e.WebMessageAsJson);
            var root = doc.RootElement;
            if (!root.TryGetProperty("event", out var evEl)) return;
            string? ev = evEl.GetString();
            if (ev == "avatar_loaded")
            {
                string id = root.TryGetProperty("avatar_id", out var idEl) ? idEl.GetString() ?? "?" : "?";
                int bones = root.TryGetProperty("bones", out var bEl) ? bEl.GetInt32() : 0;
                int morphs = root.TryGetProperty("morphs", out var mEl) ? mEl.GetInt32() : 0;
                StatusChanged?.Invoke($"Loaded avatar {id} ({bones} bones, {morphs} morph channels).");
            }
            else if (ev == "telemetry")
            {
                int fps = root.TryGetProperty("fps", out var fEl) ? fEl.GetInt32() : 0;
                double lat = root.TryGetProperty("render_latency_ms", out var lEl) ? lEl.GetDouble() : 0.0;
                TelemetryUpdated?.Invoke(fps, lat);
            }
            else if (ev == "error")
            {
                string msg = root.TryGetProperty("message", out var mEl) ? mEl.GetString() ?? "Viewer error" : "Viewer error";
                StatusChanged?.Invoke($"Viewer error: {msg}");
            }
        }
        catch { }
    }

    public void SetClickThrough(bool enabled)
    {
        _clickThrough = enabled;
        Win32OverlayHelper.ApplyOverlayExStyle(_hwnd, clickThrough: _clickThrough, noActivate: true);
    }

    public void SetOverlaySizeAndPosition(MonitorBounds monitor, OverlayCorner corner, double sizeDip)
    {
        Width = sizeDip;
        Height = sizeDip;
        double dpi = VisualTreeHelper.GetDpi(this).DpiScaleX;
        var (left, top) = Win32OverlayHelper.ComputeCornerPosition(monitor, sizeDip, corner, dpi);
        Left = left;
        Top = top;
    }

    public void PostMessageToViewer(object payload)
    {
        if (!_webViewReady || WebView.CoreWebView2 is null) return;
        string json = JsonSerializer.Serialize(payload);
        Dispatcher.BeginInvoke(() =>
        {
            try
            {
                WebView.CoreWebView2?.PostWebMessageAsJson(json);
            }
            catch { }
        });
    }

    public void LoadAvatarPackDirectory(string packDirectory)
    {
        if (!_webViewReady || WebView.CoreWebView2 is null) return;
        if (!File.Exists(Path.Combine(packDirectory, "rig.json")))
        {
            StatusChanged?.Invoke($"Selected folder does not contain rig.json: {packDirectory}");
            return;
        }
        WebView.CoreWebView2.SetVirtualHostNameToFolderMapping(
            "avatar.local",
            packDirectory,
            CoreWebView2HostResourceAccessKind.Allow);
        PostMessageToViewer(new
        {
            type = "load_avatar",
            rigUrl = "https://avatar.local/rig.json",
            glbUrl = "https://avatar.local/avatar.glb",
        });
    }

    public void SendPoseFrame(JsonElement frame) =>
        PostMessageToViewer(new { type = "pose", frame });

    public void CloseMouthIdle() =>
        PostMessageToViewer(new { type = "close_mouth" });

    public void SetCamera(string cameraName) =>
        PostMessageToViewer(new { type = "set_camera", camera = cameraName });

    public void SetHudVisible(bool visible) =>
        PostMessageToViewer(new { type = "set_hud", visible });

    public void LoadOfflinePerformance(JsonElement perf) =>
        PostMessageToViewer(new { type = "load_performance", performance = perf });

    public void PlayOfflinePerformance() => PostMessageToViewer(new { type = "play_performance" });
    public void PauseOfflinePerformance() => PostMessageToViewer(new { type = "pause_performance" });
    public void StopOfflinePerformance() => PostMessageToViewer(new { type = "stop_performance" });
}
