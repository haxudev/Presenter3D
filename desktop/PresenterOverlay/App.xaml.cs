using System.Windows;

namespace PresenterOverlay;

public partial class App : Application
{
    protected override void OnStartup(StartupEventArgs e)
    {
        base.OnStartup(e);
        var overlay = new MainWindow();
        var controls = new ControlWindow(overlay);
        MainWindow = controls;
        overlay.Show();
        controls.Show();
    }
}
