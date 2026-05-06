import sqlite3
import os
from datetime import datetime

class DatabaseManager:
    def __init__(self, db_path='data/recognition_history.db'):
        self.db_path = db_path
        self.conn = None
        self.cursor = None
        self.init_db()
    
    def init_db(self):
        """初始化数据库"""
        # 创建数据目录
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        
        # 连接数据库
        self.conn = sqlite3.connect(self.db_path)
        self.cursor = self.conn.cursor()
        
        # 创建表
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS recognition_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                action TEXT NOT NULL,
                confidence REAL NOT NULL,
                probabilities TEXT
            )
        ''')
        self.conn.commit()
        print(f"数据库初始化完成：{self.db_path}")
    
    def insert_record(self, action, confidence, probabilities):
        """插入识别记录"""
        timestamp = datetime.now().isoformat()
        # 将概率字典转换为字符串
        probabilities_str = str(probabilities)
        
        self.cursor.execute('''
            INSERT INTO recognition_history (timestamp, action, confidence, probabilities)
            VALUES (?, ?, ?, ?)
        ''', (timestamp, action, confidence, probabilities_str))
        self.conn.commit()
    
    def get_all_records(self):
        """获取所有记录"""
        self.cursor.execute('''
            SELECT id, timestamp, action, confidence, probabilities
            FROM recognition_history
            ORDER BY timestamp DESC
        ''')
        return self.cursor.fetchall()
    
    def get_records_by_time_range(self, start_time, end_time):
        """按时间范围获取记录"""
        self.cursor.execute('''
            SELECT id, timestamp, action, confidence, probabilities
            FROM recognition_history
            WHERE timestamp BETWEEN ? AND ?
            ORDER BY timestamp DESC
        ''', (start_time, end_time))
        return self.cursor.fetchall()
    
    def get_records_by_action(self, action):
        """按动作类型获取记录"""
        self.cursor.execute('''
            SELECT id, timestamp, action, confidence, probabilities
            FROM recognition_history
            WHERE action = ?
            ORDER BY timestamp DESC
        ''', (action,))
        return self.cursor.fetchall()
    
    def get_statistics(self):
        """获取统计信息"""
        # 动作类型统计
        self.cursor.execute('''
            SELECT action, COUNT(*) as count
            FROM recognition_history
            GROUP BY action
            ORDER BY count DESC
        ''')
        action_stats = self.cursor.fetchall()
        
        # 平均置信度
        self.cursor.execute('''
            SELECT AVG(confidence) as avg_confidence
            FROM recognition_history
        ''')
        avg_confidence = self.cursor.fetchone()[0]
        
        return {
            'action_stats': action_stats,
            'avg_confidence': avg_confidence
        }
    
    def close(self):
        """关闭数据库连接"""
        if self.conn:
            self.conn.close()
            print("数据库连接已关闭")

if __name__ == "__main__":
    db = DatabaseManager()
    
    # 测试插入记录
    test_probabilities = {"tap": 0.9, "double_tap": 0.1}
    db.insert_record("tap", 0.9, test_probabilities)
    print("测试记录已插入")
    
    # 测试获取所有记录
    records = db.get_all_records()
    print(f"获取到 {len(records)} 条记录")
    for record in records:
        print(record)
    
    # 测试获取统计信息
    stats = db.get_statistics()
    print("统计信息：")
    print(f"动作统计：{stats['action_stats']}")
    print(f"平均置信度：{stats['avg_confidence']:.4f}")
    
    db.close()
