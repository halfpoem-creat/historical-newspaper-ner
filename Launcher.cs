// 编译方法见 README。只启动本机的 Python 服务，关闭此控制台即可结束演示。
using System;
using System.Diagnostics;
using System.IO;
using System.Text;

internal static class Launcher
{
    private static int Main(string[] args)
    {
        Console.OutputEncoding = new UTF8Encoding(false);
        string root = AppDomain.CurrentDomain.BaseDirectory;
        Directory.SetCurrentDirectory(root);
        bool headless = Array.IndexOf(args, "--no-browser") >= 0;
        try
        {
            string weights = Path.Combine("model", "model.safetensors");
            if (!File.Exists("server.py") || !File.Exists("web/index.html"))
                throw new FileNotFoundException("请先完整解压项目，启动程序应与 server.py 位于同一目录。");
            if (!File.Exists(weights) || new FileInfo(weights).Length < 1024)
                throw new FileNotFoundException("缺少模型权重。请完整解压离线包，或在仓库目录运行 git lfs pull。");

            // 离线压缩包带 runtime，直接克隆源码时可以用项目虚拟环境。
            string python = "python.exe";
            foreach (string name in new[] { @"runtime\python.exe", @".venv\Scripts\python.exe" })
            {
                if (File.Exists(name)) { python = Path.GetFullPath(name); break; }
            }
            Console.WriteLine("正在加载报刊地名识别模型，请保留此窗口。");
            var info = new ProcessStartInfo(python, "-B server.py" + (headless ? " --no-browser" : ""));
            info.WorkingDirectory = root;
            info.UseShellExecute = false;
            using (var service = Process.Start(info))
            {
                service.WaitForExit();
                if (service.ExitCode == 0) return 0;
                Console.Error.WriteLine("服务未正常启动，请按 README.md 检查依赖与模型文件。");
            }
        }
        catch (Exception err) { Console.Error.WriteLine(err.Message); }
        if (!headless && !Console.IsInputRedirected)
        {
            Console.WriteLine("按回车键退出。");
            Console.ReadLine();
        }
        return 1;
    }
}
