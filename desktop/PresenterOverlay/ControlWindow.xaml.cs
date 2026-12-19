using System.IO;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using Microsoft.Win32;
using PresenterOverlay.Audio;
using PresenterOverlay.Bridge;

namespace PresenterOverlay;

public partial class ControlWindow : Window
{
    private readonly MainWindow _overlay;
    private readonly PresenterBridge _bridge = new();
    private readonly MicCaptureService _mic = new();
    private IReadOnlyList<MonitorBounds> _monitors = Array.Empty<MonitorBounds>();
    private CancellationTokenSource? _wavStreamCts;

    public ControlWindow(MainWindow overlay)
    {
        InitializeComponent();
        _overlay = overlay;

        _overlay.StatusChanged += msg => Dispatcher.BeginInvoke(() => TxtStatus.Text = msg);
        _overlay.TelemetryUpdated += (fps, lat) => Dispatcher.BeginInvoke(() =>
            TxtTelemetry.Text = $"FPS: {fps} | Pose->Render: {lat:F1} ms | Mic: {_mic.Status}");

        _bridge.PoseFrameReceived += frame => _overlay.SendPoseFrame(frame);
        _bridge.BridgeError += err => Dispatcher.BeginInvoke(() => TxtStatus.Text = $"Stream bridge: {err}");

        _mic.PcmChunkAvailable += (bytes, sr) =>
        {
            if (_bridge.IsRunning) _ = _bridge.SendPcmAsync(bytes, sr);
        };
        _mic.FaultOccurred += fault => Dispatcher.BeginInvoke(() =>
        {
            _overlay.CloseMouthIdle();
            _ = _bridge.ResetAsync();
            BtnMicToggle.Content = "Enable Microphone (Opt-In)";
            TxtFault.Text = $"{fault.Message}\nRecovery: {fault.RecoveryHint}";
            FaultBanner.Visibility = Visibility.Visible;
            TxtStatus.Text = "Microphone faulted — avatar mouth closed safely.";
        });
        _mic.StatusChanged += st => Dispatcher.BeginInvoke(() =>
        {
            BtnMicToggle.Content = st == MicStatus.Listening ? "Disable Microphone" : "Enable Microphone (Opt-In)";
            if (st == MicStatus.Listening) FaultBanner.Visibility = Visibility.Collapsed;
        });

        Loaded += OnLoaded;
        Closed += (_, _) =>
        {
            _wavStreamCts?.Cancel();
            _mic.Dispose();
            _bridge.Dispose();
            _overlay.Close();
        };
    }

    private void OnLoaded(object sender, RoutedEventArgs e)
    {
        _monitors = Win32OverlayHelper.GetMonitors();
        CmbMonitor.ItemsSource = _monitors.Select(m => m.Name).ToList();
        int primaryIdx = 0;
        for (int i = 0; i < _monitors.Count; i++)
        {
            if (_monitors[i].IsPrimary) { primaryIdx = i; break; }
        }
        CmbMonitor.SelectedIndex = primaryIdx;
        ApplyPlacement();
    }

    private void ApplyPlacement()
    {
        if (_monitors.Count == 0 || CmbMonitor.SelectedIndex < 0) return;
        var mon = _monitors[CmbMonitor.SelectedIndex];
        string cornerText = (CmbCorner.SelectedItem as ComboBoxItem)?.Content?.ToString() ?? "BottomRight";
        var corner = Enum.TryParse<OverlayCorner>(cornerText, out var c) ? c : OverlayCorner.BottomRight;
        string sizeText = (CmbSize.SelectedItem as ComboBoxItem)?.Content?.ToString() ?? "360";
        double sizeDip = double.TryParse(sizeText, out var s) ? s : 360.0;
        _overlay.SetOverlaySizeAndPosition(mon, corner, sizeDip);
    }

    private void OnPlacementChanged(object sender, SelectionChangedEventArgs e) => ApplyPlacement();

    private void OnWindowToggle(object sender, RoutedEventArgs e)
    {
        if (!IsLoaded) return;
        _overlay.Visibility = ChkVisible.IsChecked == true ? Visibility.Visible : Visibility.Hidden;
        _overlay.SetClickThrough(ChkClickThrough.IsChecked == true);
        _overlay.Topmost = ChkTopmost.IsChecked == true;
        _overlay.SetHudVisible(ChkHud.IsChecked == true);
    }

    private void OnBrowseAvatarPack(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFileDialog
        {
            Title = "Select rig.json inside an avatar-pack folder",
            Filter = "Presenter3D Rig (rig.json)|rig.json|JSON files (*.json)|*.json",
        };
        if (dlg.ShowDialog() == true)
        {
            string dir = Path.GetDirectoryName(dlg.FileName) ?? "";
            TxtAvatarPack.Text = dir;
            _overlay.LoadAvatarPackDirectory(dir);
        }
    }

    private void OnBrowseCli(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFileDialog
        {
            Title = "Select presenter3d CLI executable",
            Filter = "Executable (*.exe)|*.exe|All files (*.*)|*.*",
        };
        if (dlg.ShowDialog() == true) TxtCliPath.Text = dlg.FileName;
    }

    private void OnCameraHalf(object sender, RoutedEventArgs e) => _overlay.SetCamera("half");
    private void OnCameraClose(object sender, RoutedEventArgs e) => _overlay.SetCamera("close");
    private void OnCameraTurn(object sender, RoutedEventArgs e) => _overlay.SetCamera("turn");

    private void OnLoadPerformance(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFileDialog
        {
            Title = "Select performance.json",
            Filter = "Performance JSON (*.json)|*.json",
        };
        if (dlg.ShowDialog() == true)
        {
            try
            {
                using var doc = JsonDocument.Parse(File.ReadAllText(dlg.FileName));
                _overlay.LoadOfflinePerformance(doc.RootElement.Clone());
                TxtStatus.Text = $"Loaded offline performance: {Path.GetFileName(dlg.FileName)}";
            }
            catch (Exception ex)
            {
                TxtStatus.Text = $"Failed to load performance.json: {ex.Message}";
            }
        }
    }

    private void OnPlayOffline(object sender, RoutedEventArgs e) => _overlay.PlayOfflinePerformance();
    private void OnPauseOffline(object sender, RoutedEventArgs e) => _overlay.PauseOfflinePerformance();
    private void OnStopOffline(object sender, RoutedEventArgs e) => _overlay.StopOfflinePerformance();

    private async Task<bool> EnsureBridgeAsync(int sampleRate = 16000)
    {
        if (_bridge.IsRunning) return true;
        try
        {
            string? rigDir = string.IsNullOrWhiteSpace(TxtAvatarPack.Text) ? null : TxtAvatarPack.Text.Trim();
            await _bridge.StartAsync(TxtCliPath.Text.Trim(), rigDir, sampleRate);
            TxtStatus.Text = "Started presenter3d stream-pipe (stdio NDJSON).";
            return true;
        }
        catch (Exception ex)
        {
            TxtStatus.Text = $"Failed to start presenter3d stream-pipe: {ex.Message}";
            return false;
        }
    }

    private async void OnStreamWavLive(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFileDialog
        {
            Title = "Select WAV file to stream live through StreamSession",
            Filter = "WAV Audio (*.wav)|*.wav",
        };
        if (dlg.ShowDialog() != true) return;
        if (!await EnsureBridgeAsync(24000)) return;

        _wavStreamCts?.Cancel();
        _wavStreamCts = new CancellationTokenSource();
        TxtStatus.Text = $"Streaming live PCM from {Path.GetFileName(dlg.FileName)}...";
        try
        {
            await _bridge.StreamWavRealtimeAsync(dlg.FileName, chunkMs: 20, _wavStreamCts.Token);
            TxtStatus.Text = $"Finished real-time WAV stream: {Path.GetFileName(dlg.FileName)}";
        }
        catch (OperationCanceledException) { }
        catch (Exception ex)
        {
            TxtStatus.Text = $"WAV stream error: {ex.Message}";
        }
    }

    private async void OnToggleMic(object sender, RoutedEventArgs e)
    {
        if (_mic.Status == MicStatus.Listening)
        {
            _mic.Stop();
            _overlay.CloseMouthIdle();
            await _bridge.ResetAsync();
            TxtStatus.Text = "Microphone disabled — avatar mouth closed.";
            return;
        }
        if (!await EnsureBridgeAsync(16000)) return;
        if (_mic.TryStart())
        {
            TxtStatus.Text = "Microphone active (explicit opt-in; no audio saved or played back).";
        }
    }

    private async void SendLiveCue(object cue)
    {
        if (!await EnsureBridgeAsync()) return;
        await _bridge.SendCueAsync(cue);
    }

    private void OnCueFold(object sender, RoutedEventArgs e) => SendLiveCue(new { kind = "pose", target = "fold" });
    private void OnCueTalk(object sender, RoutedEventArgs e) => SendLiveCue(new { kind = "pose", target = "talk" });
    private void OnCueOpenPalm(object sender, RoutedEventArgs e) => SendLiveCue(new { kind = "pose", target = "openPalm.R" });
    private void OnCueNod(object sender, RoutedEventArgs e) => SendLiveCue(new { kind = "nod", intensity = 1.0 });
    private void OnCueSmile(object sender, RoutedEventArgs e) => SendLiveCue(new { kind = "expression", target = "smile", intensity = 0.85 });
    private void OnCueGazeRight(object sender, RoutedEventArgs e) => SendLiveCue(new { kind = "gaze", direction = "right", intensity = 0.75 });
}
