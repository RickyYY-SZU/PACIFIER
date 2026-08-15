import os
import subprocess
import sys


def main():
    # 获取当前工作目录
    current_dir = os.getcwd()
    print(f"当前工作目录: {current_dir}")

    # 查找所有以"testReal"开头且以".py"结尾的文件
    script_files = []
    for file_name in os.listdir(current_dir):
        if file_name.startswith('testReal') and file_name.endswith('.py'):
            script_files.append(file_name)

    if not script_files:
        print("未找到以'testReal'开头的Python脚本文件")
        return

    # 按文件名排序（可选）
    script_files.sort()

    print(f"找到 {len(script_files)} 个脚本文件:")
    for i, script in enumerate(script_files, 1):
        print(f"{i}. {script}")

    print("\n开始执行脚本...")
    print("=" * 50)

    # 循环执行每个脚本
    for script_file in script_files:
        script_path = os.path.join(current_dir, script_file)

        print(f"\n正在执行: {script_file}")
        print("-" * 30)

        try:
            # 使用当前Python解释器执行脚本
            result = subprocess.run(
                [sys.executable, script_path],
                check=True,
                capture_output=False,  # 设置为True可以捕获输出，False直接显示在控制台
                text=True
            )
            print(f"✓ {script_file} 执行成功")

        except subprocess.CalledProcessError as e:
            print(f"✗ {script_file} 执行失败: {e}")
            # 可以选择继续执行下一个脚本，或者中断
            # 如果希望某个脚本失败时继续执行其他的，可以移除break
            # break  # 移除这行注释，如果希望失败时停止执行后续脚本

        except FileNotFoundError:
            print(f"✗ 找不到文件: {script_file}")

        except Exception as e:
            print(f"✗ 执行 {script_file} 时发生未知错误: {e}")

    print("=" * 50)
    print("所有脚本执行完成")


if __name__ == "__main__":
    main()