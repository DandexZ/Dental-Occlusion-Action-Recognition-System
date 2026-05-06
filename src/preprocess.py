import wave
import numpy as np
import os
from scipy import signal
from scipy.io import wavfile
import noisereduce as nr

# ===================== 配置参数（直接用，无需修改）=====================
RAW_DIR = "data/raw"          # 原始音频路径
PROCESSED_DIR = "data/processed"  # 处理后保存路径
TARGET_SR = 44100            # 目标采样率（你的录制采样率）
PRE_TIME = 0.05              # 动作前保留 50ms
POST_TIME = 0.1              # 动作后保留 100ms
ENERGY_PERCENTILE = 10       # 取能量分布的第10百分位作为静音能量
THRESHOLD_RATIO = 0.1        # 峰值能量的10%作为阈值
LOWPASS_CUTOFF = 5           # 能量包络低通滤波截止频率(Hz)
BANDPASS_LOW = 500            # 带通滤波下限频率(Hz)，过滤500Hz以下的低频噪声
BANDPASS_HIGH = 2500           # 带通滤波上限频率(Hz)，过滤2500Hz以上的高频噪声
MAX_SILENCE_GAP = 0.5        # 活动段内允许的最大静默间隔(秒)，用于处理grind/long press等中间有短暂停顿的动作

# 创建输出文件夹（动态根据实际用户目录创建）
os.makedirs(PROCESSED_DIR, exist_ok=True)

# ===================== 核心函数 =====================
def read_wav(file_path):
    """读取双声道WAV文件，返回 采样率, 音频数据(float32)"""
    with wave.open(file_path, 'rb') as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        n_frames = wf.getnframes()
        audio_data = np.frombuffer(wf.readframes(n_frames), dtype=np.int16)
        # 双声道处理：展平为 (n_samples, 2)
        audio_data = audio_data.reshape(-1, n_channels)
        # 转换为浮点型 [-1, 1]
        audio_data = audio_data / 32768.0
    return sr, audio_data

def compute_energy_envelope(audio, sr, cutoff=LOWPASS_CUTOFF):
    """计算平滑能量包络：取绝对值 + 低通滤波"""
    # 双声道取平均能量
    mono_audio = np.mean(audio, axis=1)
    # 取绝对值
    abs_signal = np.abs(mono_audio)
    # 低通滤波（平滑能量包络）
    nyquist = 0.5 * sr
    norm_cutoff = cutoff / nyquist
    b, a = signal.butter(2, norm_cutoff, btype='low')
    env = signal.filtfilt(b, a, abs_signal)
    return env

def denoise_tooth_audio(audio, sr):
    """使用noisereduce进行降噪"""
    if len(audio.shape) == 2:
        mono_audio = np.mean(audio, axis=1)
    else:
        mono_audio = audio
    
    reduced_noise = nr.reduce_noise(
        y=mono_audio,
        sr=sr,
        stationary=True,
        prop_decrease=0.8
    )
    
    if len(audio.shape) == 2:
        clean = np.column_stack([reduced_noise, reduced_noise])
    else:
        clean = reduced_noise
    
    return clean

def detect_active_segments(envelope, sr, threshold):
    """检测能量超过阈值的连续活动段"""
    active_mask = envelope > threshold
    segments = []
    start = None
    for i, val in enumerate(active_mask):
        if val and start is None:
            start = i
        elif not val and start is not None:
            end = i
            segments.append((start, end))
            start = None
    if start is not None:
        segments.append((start, len(active_mask)))

    if len(segments) <= 1:
        return segments
    
    def gap_small_enough(gap_samples):
        return gap_samples <= int(MAX_SILENCE_GAP * sr)
    
    merged_segments = [segments[0]]
    for current_start, current_end in segments[1:]:
        last_start, last_end = merged_segments[-1]
        gap = current_start - last_end
        
        if gap_small_enough(gap):
            merged_segments[-1] = (last_start, current_end)
        else:
            merged_segments.append((current_start, current_end))
    
    return merged_segments

def normalize_audio(audio):
    """幅度归一化：最大值归一化到[-1,1]"""
    max_val = np.max(np.abs(audio))
    if max_val > 0:
        audio = audio / max_val
    return audio

def save_wav(file_path, audio, sr):
    """保存处理后的WAV文件"""
    # 转回int16
    audio_int = (audio * 32767).astype(np.int16)
    wavfile.write(file_path, sr, audio_int)

# ===================== 批量处理主流程 =====================
def process_all_files():
    # 遍历原始数据文件夹（子文件夹为用户目录，如usr0, usr1...）
    for user_dir in os.listdir(RAW_DIR):
        user_dir_path = os.path.join(RAW_DIR, user_dir)
        if not os.path.isdir(user_dir_path):
            continue
        
        # 为当前用户创建输出目录
        processed_user_dir = os.path.join(PROCESSED_DIR, user_dir)
        os.makedirs(processed_user_dir, exist_ok=True)
        
        for action_name in os.listdir(user_dir_path):
            action_path = os.path.join(user_dir_path, action_name)
            if not os.path.isdir(action_path):
                continue
            
            # 为当前动作创建输出目录
            processed_action_dir = os.path.join(processed_user_dir, action_name)
            os.makedirs(processed_action_dir, exist_ok=True)
            
            print(f"\n===== 正在处理：{user_dir}/{action_name} =====")
            file_list = sorted([f for f in os.listdir(action_path) if f.endswith('.wav')])
            
            for idx, wav_file in enumerate(file_list):
                file_path = os.path.join(action_path, wav_file)
                try:
                    # 1. 读取音频
                    sr, audio = read_wav(file_path)
                    n_samples = len(audio)
                    
                    # 2. 去噪
                    audio = denoise_tooth_audio(audio, sr)
                    
                    # 3. 计算能量包络
                    env = compute_energy_envelope(audio, sr)
                    
                    # 4. 计算静音能量
                    silent_energy = np.percentile(env, ENERGY_PERCENTILE)
                    # 计算峰值能量
                    peak_energy = np.max(env)
                    # 基于峰值能量的相对阈值
                    threshold = max(silent_energy * 2, peak_energy * THRESHOLD_RATIO)
                    
                    # 5. 检测活动段
                    segments = detect_active_segments(env, sr, threshold)
                    print(f"--zhr-- 检测到 {len(segments)} 个活动段")
                    # 6. 只保留一个有效段（选择最长的段）
                    if segments:
                        # 计算每个段的长度并选择最长的
                        longest_segment = max(segments, key=lambda x: x[1] - x[0])
                        start, end = longest_segment
                        
                        # 前后扩展（保留缓冲）
                        start_pad = int(PRE_TIME * sr)
                        end_pad = int(POST_TIME * sr)
                        
                        seg_start = max(0, start - start_pad)
                        seg_end = min(n_samples, end + end_pad)
                        
                        # 截取片段
                        seg_audio = audio[seg_start:seg_end]
                        if len(seg_audio) < int(0.1 * sr):  # 过滤过短片段
                            print(f"  片段过短，跳过：{wav_file}")
                            continue
                        
                        # 7. 标准化：重采样（保持44.1kHz）+ 归一化
                        seg_audio = normalize_audio(seg_audio)
                        
                        # 8. 保存（路径包含用户、动作和原始文件名）
                        raw_name = os.path.splitext(wav_file)[0]
                        save_name = f"{user_dir}_{action_name}_{raw_name}.wav"
                        save_path = os.path.join(processed_action_dir, save_name)
                        save_wav(save_path, seg_audio, TARGET_SR)
                        print(f"  已保存：{save_name} | 时长：{len(seg_audio)/sr:.2f}s")
                    else:
                        print(f"  未检测到有效活动段：{wav_file}")
                
                except Exception as e:
                    print(f"处理文件 {wav_file} 失败：{str(e)}")

if __name__ == "__main__":
    process_all_files()
    print("\n✅ 所有音频处理完成！切割后的样本保存在 data/processed")
