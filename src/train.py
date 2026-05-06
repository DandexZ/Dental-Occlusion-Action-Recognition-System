import numpy as np
import os
import time
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Micro Hei']  # 指定默认字体
plt.rcParams['axes.unicode_minus'] = False  # 解决保存图像是负号'-'显示为方块的问题

# ===================== 配置参数 =====================
DATA_DIR = "data"
FEATURES_FILE = os.path.join(DATA_DIR, "features.npy")
LABELS_FILE = os.path.join(DATA_DIR, "labels.npy")
FEATURE_NAMES_FILE = os.path.join(DATA_DIR, "feature_names.txt")
MODEL_DIR = "models"
MODEL_SAVE_PATH = os.path.join(MODEL_DIR, "random_forest_model.joblib")
FEATURE_IMPORTANCE_PATH = os.path.join(MODEL_DIR, "feature_importance.png")
CONFUSION_MATRIX_PATH = os.path.join(MODEL_DIR, "confusion_matrix.png")
RESULTS_PATH = os.path.join(MODEL_DIR, "training_results.txt")
OPTIMIZATION_RESULTS_PATH = os.path.join(MODEL_DIR, "optimization_results.txt")
MODEL_COMPARISON_PATH = os.path.join(MODEL_DIR, "model_comparison.txt")
MODEL_COMPARISON_PLOT_PATH = os.path.join(MODEL_DIR, "model_comparison.png")

# ===================== 核心函数 =====================
def load_data():
    """
    加载特征和标签数据
    """
    # 创建models文件夹
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR, exist_ok=True)
        print(f"创建了models文件夹: {MODEL_DIR}")
    
    print("正在加载数据...")
    
    # 加载特征
    if not os.path.exists(FEATURES_FILE):
        raise FileNotFoundError(f"特征文件不存在: {FEATURES_FILE}")
    X = np.load(FEATURES_FILE)
    
    # 加载标签
    if not os.path.exists(LABELS_FILE):
        raise FileNotFoundError(f"标签文件不存在: {LABELS_FILE}")
    y = np.load(LABELS_FILE)
    
    # 加载特征名称
    feature_names = []
    if os.path.exists(FEATURE_NAMES_FILE):
        with open(FEATURE_NAMES_FILE, 'r', encoding='utf-8') as f:
            feature_names = [line.strip() for line in f]
    
    print(f"数据加载完成！")
    print(f"样本数量: {len(X)}")
    print(f"特征维度: {X.shape[1]}")
    print(f"标签类别: {np.unique(y)}")
    print(f"类别分布: {np.bincount(np.unique(y, return_inverse=True)[1])}")
    
    return X, y, feature_names

def train_random_forest(X, y):
    """
    训练随机森林模型
    """
    print("\n开始训练随机森林模型...")
    
    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"训练集大小: {len(X_train)}")
    print(f"测试集大小: {len(X_test)}")
    
    # 训练模型
    rf = RandomForestClassifier(
        n_estimators=100,  # 树的数量
        max_depth=None,    # 树的最大深度
        min_samples_split=2,  # 分裂所需的最小样本数
        min_samples_leaf=1,   # 叶子节点的最小样本数
        random_state=42,       # 随机种子
        n_jobs=-1              # 使用所有可用的CPU核心
    )
    
    # 训练
    rf.fit(X_train, y_train)
    
    # 预测
    y_pred = rf.predict(X_test)
    
    # 评估
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n模型评估结果:")
    print(f"准确率: {accuracy:.4f}")
    
    # 分类报告
    print("\n分类报告:")
    class_report = classification_report(y_test, y_pred)
    print(class_report)
    
    # 混淆矩阵
    print("\n混淆矩阵:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    
    # 交叉验证
    print("\n进行5折交叉验证...")
    cv_scores = cross_val_score(rf, X, y, cv=5, scoring='accuracy')
    print(f"交叉验证准确率: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    
    return rf, X_test, y_test, y_pred, accuracy, class_report, cm, cv_scores

def optimize_random_forest(X, y):
    """
    使用网格搜索优化随机森林参数，训练最优模型
    """
    print("\n开始优化随机森林参数...")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    param_grid = {
        'n_estimators': [50, 100, 150, 200],
        'max_depth': [None, 10, 20, 30],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }

    rf = RandomForestClassifier(random_state=42, n_jobs=-1)

    grid_search = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        cv=5,
        scoring='accuracy',
        n_jobs=-1,
        verbose=1
    )

    start_time = time.time()
    grid_search.fit(X_train, y_train)
    end_time = time.time()

    best_params = grid_search.best_params_
    best_score = grid_search.best_score_

    print(f"\n随机森林参数优化完成！")
    print(f"最佳参数: {best_params}")
    print(f"最佳交叉验证分数: {best_score:.4f}")
    print(f"搜索时间: {end_time - start_time:.2f} 秒")

    best_rf = grid_search.best_estimator_
    best_rf.fit(X_train, y_train)

    y_pred = best_rf.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_pred)
    print(f"测试集准确率: {test_accuracy:.4f}")

    with open(OPTIMIZATION_RESULTS_PATH, 'w', encoding='utf-8') as f:
        f.write("# 随机森林参数优化结果\n")
        f.write(f"\n搜索时间: {end_time - start_time:.2f} 秒")
        f.write(f"\n最佳参数: {best_params}")
        f.write(f"\n最佳交叉验证分数: {best_score:.4f}")
        f.write(f"\n测试集准确率: {test_accuracy:.4f}")
        f.write("\n\n分类报告:\n")
        f.write(classification_report(y_test, y_pred))

    print(f"参数优化结果已保存到: {OPTIMIZATION_RESULTS_PATH}")

    return best_rf, best_params, best_score, test_accuracy, X_test, y_test, y_pred

def compare_models(X, y):
    """
    比较多种机器学习模型，找出最优模型
    """
    print("\n开始比较不同的机器学习模型...")

    models = {
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        'SVM': SVC(kernel='rbf', random_state=42),
        'KNN': KNeighborsClassifier(n_neighbors=5),
        'Decision Tree': DecisionTreeClassifier(random_state=42)
    }

    results = {}

    for model_name, model in models.items():
        print(f"\n评估 {model_name}...")
        start_time = time.time()

        cv_scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
        end_time = time.time()

        mean_score = cv_scores.mean()
        std_score = cv_scores.std()

        results[model_name] = {
            'mean_accuracy': mean_score,
            'std_accuracy': std_score,
            'time': end_time - start_time,
            'cv_scores': cv_scores
        }

        print(f"{model_name} 交叉验证准确率: {mean_score:.4f} ± {std_score:.4f}")
        print(f"评估时间: {end_time - start_time:.2f} 秒")

    best_model_name = max(results, key=lambda x: results[x]['mean_accuracy'])
    best_model = models[best_model_name]

    print(f"\n最佳模型: {best_model_name}")
    print(f"最佳模型准确率: {results[best_model_name]['mean_accuracy']:.4f} ± {results[best_model_name]['std_accuracy']:.4f}")

    with open(MODEL_COMPARISON_PATH, 'w', encoding='utf-8') as f:
        f.write("# 模型比较结果\n")
        for model_name, result in results.items():
            f.write(f"\n{model_name}:")
            f.write(f"\n  平均准确率: {result['mean_accuracy']:.4f}")
            f.write(f"\n  标准差: {result['std_accuracy']:.4f}")
            f.write(f"\n  评估时间: {result['time']:.2f} 秒")
            f.write(f"\n  交叉验证分数: {result['cv_scores']}")
        f.write(f"\n\n最佳模型: {best_model_name}")
        f.write(f"\n最佳模型准确率: {results[best_model_name]['mean_accuracy']:.4f} ± {results[best_model_name]['std_accuracy']:.4f}")

    plt.figure(figsize=(12, 6))
    model_names = list(results.keys())
    accuracies = [results[name]['mean_accuracy'] for name in model_names]
    stds = [results[name]['std_accuracy'] for name in model_names]

    plt.bar(model_names, accuracies, yerr=stds, capsize=5)
    plt.title('不同机器学习模型性能比较')
    plt.xlabel('模型')
    plt.ylabel('交叉验证准确率')
    plt.ylim(0.6, 1.0)
    plt.grid(axis='y', alpha=0.3)

    for i, (acc, std) in enumerate(zip(accuracies, stds)):
        plt.text(i, acc + 0.01, f'{acc:.4f} ± {std:.4f}', ha='center')

    plt.tight_layout()
    plt.savefig(MODEL_COMPARISON_PLOT_PATH)
    plt.close()

    print(f"模型比较结果已保存到: {MODEL_COMPARISON_PATH}")
    print(f"模型比较图已保存到: {MODEL_COMPARISON_PLOT_PATH}")

    return best_model, best_model_name, results

def plot_feature_importance(model, feature_names):
    """
    绘制特征重要性
    """
    if not feature_names:
        feature_names = [f"feature_{i}" for i in range(model.n_features_in_)]
    
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    plt.figure(figsize=(12, 8))
    plt.title('特征重要性')
    plt.bar(range(len(importances)), importances[indices])
    plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(FEATURE_IMPORTANCE_PATH)
    plt.close()
    print(f"特征重要性图已保存到 {FEATURE_IMPORTANCE_PATH}")

def save_model(model, save_path):
    """
    保存模型
    """
    joblib.dump(model, save_path)
    print(f"模型已保存到: {save_path}")

def plot_confusion_matrix(cm, y):
    """
    绘制混淆矩阵图
    """
    classes = np.unique(y)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes, yticklabels=classes)
    plt.title('混淆矩阵')
    plt.xlabel('预测标签')
    plt.ylabel('真实标签')
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH)
    plt.close()
    print(f"混淆矩阵图已保存到: {CONFUSION_MATRIX_PATH}")

def save_training_results(accuracy, class_report, cv_scores, y):
    """
    保存训练结果到文件
    """
    with open(RESULTS_PATH, 'w', encoding='utf-8') as f:
        f.write("# 训练结果\n")
        f.write(f"\n样本数量: {len(y)}")
        f.write(f"\n类别: {np.unique(y)}")
        f.write(f"\n\n测试集准确率: {accuracy:.4f}")
        f.write(f"\n\n5折交叉验证准确率: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        f.write("\n\n分类报告:\n")
        f.write(class_report)
        f.write("\n\n混淆矩阵已保存为图片: confusion_matrix.png")
    print(f"训练结果已保存到: {RESULTS_PATH}")

def main():
    """
    主函数 - 训练最优模型
    """
    try:
        X, y, feature_names = load_data()

        compare_models(X, y)

        best_rf, best_params, best_score, test_accuracy, X_test, y_test, y_pred = optimize_random_forest(X, y)

        cm = confusion_matrix(y_test, y_pred)
        plot_feature_importance(best_rf, feature_names)
        plot_confusion_matrix(cm, y)
        save_model(best_rf, MODEL_SAVE_PATH)

        print("\n训练完成！")
        print(f"最优模型: 随机森林 (优化后参数: {best_params})")
        print(f"测试集准确率: {test_accuracy:.4f}")

    except Exception as e:
        print(f"出错了: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
