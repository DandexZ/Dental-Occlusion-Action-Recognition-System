import pyaudio 
import wave 
import numpy as np 
import matplotlib.pyplot as plt 
import time 
import os

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Micro Hei']  # 指定默认字体
plt.rcParams['axes.unicode_minus'] = False  # 解决保存图像是负号'-'显示为方块的问题

# ===================== 核心配置（适配立体声麦克风口）=====================
# 创建数据目录（如果不存在）
os.makedirs('data/raw', exist_ok=True)
os.makedirs('data/processed', exist_ok=True)

FORMAT = pyaudio.paInt16       # 16位采样（声卡标准，匹配耳机振膜的电信号精度）
CHANNELS = 2                   # 立体声（关键：采集左/右两个声道，对应耳机左右扬声器）
RATE = 44100                   # 采样率44.1kHz（声卡默认，足够捕捉牙齿振动的高频特征）
CHUNK = 1024                   # 每次读取的帧数（越小越实时，越大越稳定）
RECORD_SECONDS = 5             # 采集时长（秒）
OUTPUT_FILE = "data/raw/usr2/long_press/.wav"  # 保存的振动信号文件
os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

# ===================== 第一步：找到立体声麦克风口的设备编号（关键）=====================
def get_stereo_mic_index():
    """
    遍历系统音频设备，找到立体声麦克风口（对应插的耳机）的设备编号
    输出示例：设备2 -> 名称：Realtek Stereo Mic（就是你的耳机）
    """
    p = pyaudio.PyAudio()
    mic_index = -1
    print("===== 系统音频输入设备列表 =====")
    for i in range(p.get_device_count()):
        dev_info = p.get_device_info_by_index(i)
        # 筛选：输入设备 + 支持立体声（maxInputChannels=2） + 名称含麦克风/耳机
        if (dev_info['maxInputChannels'] >= 2 and
            dev_info['hostApi'] == 0 and  # Windows/Linux默认音频接口
            ('mic' in dev_info['name'].lower() or '耳机' in dev_info['name'] or 'headset' in dev_info['name'].lower())):
            print(f"设备编号 {i}：{dev_info['name']}（支持立体声输入）")
            mic_index = i
    p.terminate()
    if mic_index == -1:
        raise Exception("未找到立体声麦克风口！请确认耳机插紧麦克风口，且系统识别到设备")
    return mic_index

# ===================== 第二步：采集双声道振动信号 =====================
def record_vibration(mic_index, index):
    p = pyaudio.PyAudio()
    
    # 打开音频流：核心是从立体声麦克风口读取双声道输入
    # 这里的input就是「耳机左右扬声器作为振动传感器」产生的电信号
    stream = p.open(
        format=FORMAT,
        channels=CHANNELS,
        rate=RATE,
        input=True,          # 开启输入模式（读取信号，而非输出声音）
        input_device_index=mic_index,  # 指定立体声麦克风口的设备编号
        frames_per_buffer=CHUNK,
        start=False          # 先不启动，等提示后开始
    )

    print("\n===== 准备采集 =====")
    print("请将耳机左右扬声器贴紧左右脸颊（耳廓下方），按回车键开始采集（5秒）...")
    input()  # 等待用户确认
    stream.start_stream()
    print("采集ing... 请做牙齿轻叩/滑动动作（比如先叩左侧牙齿，再叩右侧牙齿）")
    
    frames = []
    start_time = time.time()
    
    # 循环采集：每次读取CHUNK帧，存入列表
    while time.time() - start_time < RECORD_SECONDS:
        # 核心：从麦克风口读取「耳机左右扬声器」的振动电信号
        data = stream.read(CHUNK)
        frames.append(data)
    
    print("采集完成！")
    stream.stop_stream()
    stream.close()
    p.terminate()

    # 保存为WAV文件（方便后续分析）
    outFile = OUTPUT_FILE.replace(".wav", f"{index}.wav")
    wf = wave.open(outFile, 'wb')
    wf.setnchannels(CHANNELS)
    wf.setsampwidth(p.get_sample_size(FORMAT))
    wf.setframerate(RATE)
    wf.writeframes(b''.join(frames))
    wf.close()
    print(f"信号已保存为：{outFile}")
    return outFile

# ===================== 主函数（一键运行）=====================
if __name__ == "__main__":
    # 安装依赖提示（如果没装的话）
    # pip install pyaudio numpy matplotlib wave
    try:
        # 1. 找立体声麦克风口编号
        mic_idx = get_stereo_mic_index()
        # 2. 采集振动信号
        for i in range(30):
            wav_path = record_vibration(mic_idx, i)
    except Exception as e:
        print(f"出错了：{e}")
