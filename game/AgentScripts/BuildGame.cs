using System.Linq;
using UnityEditor;
using UnityEditor.Build.Reporting;

// Build gry (Windows 64-bit) do katalogu Build/ - do uczenia na kilku instancjach bez edytora.
// unity command script run --file AgentScripts/BuildGame.cs --entry BuildGame.Windows --timeout 900
public static class BuildGame
{
    public static string Windows()
    {
        string[] scenes = EditorBuildSettings.scenes.Where(s => s.enabled).Select(s => s.path).ToArray();
        var options = new BuildPlayerOptions
        {
            scenes = scenes,
            locationPathName = "Build/Asteroids.exe",
            target = BuildTarget.StandaloneWindows64,
            options = BuildOptions.None,
        };
        BuildReport report = BuildPipeline.BuildPlayer(options);
        var s = report.summary;
        return $"{s.result} | sceny: {string.Join(", ", scenes)} | rozmiar {s.totalSize / (1024 * 1024)} MB | " +
               $"czas {s.totalTime.TotalSeconds:F0} s | błędy {s.totalErrors}, ostrzeżenia {s.totalWarnings}";
    }
}
