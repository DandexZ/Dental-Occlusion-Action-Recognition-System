import numpy as np
import librosa
import scipy
from scipy import signal
import pywt # 用于小波变换
import os
from sklearn.preprocessing import StandardScaler

# ===================== 配置参数 =====================
PROCESSED_DIR = "data/processed"  # 处理后音频路径
TARGET_SR = 44100            # 目标采样率

# ===================== 核心函数 =====================
def extract_features(audio, sr=44100):
    """
    输入: 一个音频片段 (numpy数组) 和采样率
    输出: 一个包含所有特征的字典
    """
    features = {}
    
    # 1. 时域特征
    # 持续时间
    features['duration'] = len(audio) / sr
    
    # 过零率
    features['zcr'] = np.mean(librosa.feature.zero_crossing_rate(audio))
    
    # 幅度包络分析
    # 计算包络：低通滤波
    b, a = signal.butter(3, 30/(sr/2), btype='low') # 30Hz低通滤波器
    envelope = signal.filtfilt(b, a, np.abs(audio))
    
    # 找波峰
    peaks, properties = signal.find_peaks(
        envelope,
        height=np.percentile(envelope, 90),
        distance=int(0.1 * sr),
        prominence=0.2 * np.max(envelope)
    )
    features['num_peaks'] = len(peaks) # 峰的数量
    if len(peaks) > 1:
        features['peak_interval_avg'] = np.mean(np.diff(peaks)) / sr # 平均峰间隔（秒）
    else:
        features['peak_interval_avg'] = 0
    features['max_peak_height'] = np.max(envelope) if len(peaks)>0 else 0
    
    # 短时能量统计
    frame_length = int(0.025 * sr) # 25ms
    hop_length = int(0.01 * sr)   # 10ms
    energy = np.array([sum(abs(audio[i:i+frame_length]**2)) for i in range(0, len(audio)-frame_length, hop_length)])
    features['energy_mean'] = np.mean(energy)
    features['energy_std'] = np.std(energy)
    features['energy_entropy'] = scipy.stats.entropy(energy + 1e-10) # 能量分布的熵
    
    # 2. 频域特征
    # 频谱质心
    spectral_centroids = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]
    features['spectral_centroid_mean'] = np.mean(spectral_centroids)
    features['spectral_centroid_std'] = np.std(spectral_centroids)
    
    # 频谱带宽
    spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sr)[0]
    features['spectral_bandwidth_mean'] = np.mean(spectral_bandwidth)
    
    # 频带能量比
    fft = np.fft.rfft(audio)
    magnitude = np.abs(fft)
    freq = np.fft.rfftfreq(len(audio), 1/sr)
    
    # 定义几个关键频带 (单位: Hz)
    bands = [(0, 200), (200, 500), (500, 1000), (1000, 3000)]
    total_energy = np.sum(magnitude**2)
    for i, (low, high) in enumerate(bands):
        idx = np.where((freq >= low) & (freq < high))[0]
        band_energy = np.sum(magnitude[idx]**2) if len(idx)>0 else 0
        features[f'band_energy_ratio_{low}_{high}'] = band_energy / (total_energy + 1e-10)
    
    # 3. 时频域特征
    # 连续小波变换系数统计
    try:
        # 选择小波基，'cmor' (复Morlet小波) 或 'gaus' 常用于时频分析
        wavelet = 'cmor1.5-1.0'
        scales = np.arange(1, 128) # 尺度范围
        
        # 计算CWT系数矩阵
        coefficients, frequencies = pywt.cwt(audio, scales, wavelet, sampling_period=1.0/sr)
        # coefficients 是一个二维矩阵: (尺度数, 时间点数)
        
        # 我们关心的是系数的幅值
        coeff_abs = np.abs(coefficients)
        
        # 选取几个尺度（例如，对应高频、中频、低频），计算统计量
        # 例如，取scale=5(高频), 25(中频), 80(低频)对应的行
        selected_scales_idx = [5, 25, 80]
        for i, idx in enumerate(selected_scales_idx):
            if idx < len(scales):
                coeff_at_scale = coeff_abs[idx, :]
                features[f'cwt_scale{idx}_mean'] = np.mean(coeff_at_scale)
                features[f'cwt_scale{idx}_std'] = np.std(coeff_at_scale)
                features[f'cwt_scale{idx}_max'] = np.max(coeff_at_scale)
    except Exception as e:
        # 如果CWT计算失败，填充默认值
        selected_scales_idx = [5, 25, 80]
        for i, idx in enumerate(selected_scales_idx):
            features[f'cwt_scale{idx}_mean'] = 0
            features[f'cwt_scale{idx}_std'] = 0
            features[f'cwt_scale{idx}_max'] = 0
    
    return features

def load_audio(file_path):
    """
    加载音频文件
    """
    try:
        audio, sr = librosa.load(file_path, sr=TARGET_SR)
        # 归一化
        audio = audio / (np.max(np.abs(audio)) + 1e-8)
        return audio, sr
    except Exception as e:
        print(f"加载音频文件失败: {file_path}, 错误: {e}")
        return None, None

def process_all_files():
    """
    处理所有音频文件，提取特征
    """
    all_features = []
    all_labels = []
    all_file_paths = []
    
    # 遍历处理后的数据文件夹
    for user_dir in os.listdir(PROCESSED_DIR):
        user_dir_path = os.path.join(PROCESSED_DIR, user_dir)
        if not os.path.isdir(user_dir_path):
            continue
        
        for action_name in os.listdir(user_dir_path):
            action_path = os.path.join(user_dir_path, action_name)
            if not os.path.isdir(action_path):
                continue
            
            print(f"\n===== 正在处理：{user_dir}/{action_name} =====")
            file_list = [f for f in os.listdir(action_path) if f.endswith('.wav')]
            
            for wav_file in file_list:
                file_path = os.path.join(action_path, wav_file)
                try:
                    print(f"  正在处理：{wav_file}")
                    # 加载音频
                    audio, sr = load_audio(file_path)
                    if audio is None:
                        print(f"  跳过：{wav_file}")
                        continue
                    
                    # 提取特征
                    print(f"  提取特征中...")
                    feat_dict = extract_features(audio, sr)
                    
                    # 确保所有样本的特征顺序一致
                    feature_vector = [feat_dict[key] for key in sorted(feat_dict.keys())]
                    
                    all_features.append(feature_vector)
                    all_labels.append(action_name)
                    all_file_paths.append(file_path)
                    
                    print(f"  已提取特征：{wav_file}，特征维度：{len(feature_vector)}")
                except Exception as e:
                    print(f"处理文件 {wav_file} 失败：{str(e)}")
                    import traceback
                    traceback.print_exc()
    
    # 转换为NumPy数组
    if all_features:
        X = np.array(all_features)
        y = np.array(all_labels)
        
        # 处理缺失值
        X = np.nan_to_num(X, nan=0.0)
        
        # 特征标准化
        print("\n标准化特征数据...")
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        print(f"\n特征提取完成！")
        print(f"样本数量: {len(X_scaled)}")
        print(f"特征维度: {X_scaled.shape[1]}")
        print(f"标签类别: {np.unique(y)}")
        print(f"特征均值: {np.mean(X_scaled, axis=0).mean():.6f}")
        print(f"特征标准差: {np.std(X_scaled, axis=0).mean():.6f}")
        
        return X_scaled, y, all_file_paths, sorted(feat_dict.keys())
    else:
        print("没有提取到特征！")
        return None, None, None, None

if __name__ == "__main__":
    X, y, file_paths, feature_names = process_all_files()
    
    # 保存特征和标签
    if X is not None:
        np.save('data/features.npy', X)
        np.save('data/labels.npy', y)
        np.save('data/file_paths.npy', file_paths)
        with open('data/feature_names.txt', 'w') as f:
            for name in feature_names:
                f.write(name + '\n')
        print("\n特征已保存到 data/features.npy")
        print("标签已保存到 data/labels.npy")
        print("文件路径已保存到 data/file_paths.npy")
        print("特征名称已保存到 data/feature_names.txt")
