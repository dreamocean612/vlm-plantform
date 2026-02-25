import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

# ==========================================
# 1. 机器狗 Handler (Port: 8081)
# ==========================================
class DogSkillHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers['Content-Length'])
        data = json.loads(self.rfile.read(length))
        
        print("\n" + "🐕 "*20)
        print(f"[机器狗 8081] 收到指令: {data['action']}")
        print(f"参数详情: {data['skill_request']['args']}")
        print("🐕 "*20 + "\n")
        
        self.send_response(200)
        self.send_header('Content-type', 'application/json')
        self.end_headers()
        self.wfile.write(json.dumps({"status": "SUCCESS", "msg": "机器狗已到达"}).encode('utf-8'))

    def log_message(self, format, *args): pass # 屏蔽默认日志

# ==========================================
# 2. 人形机器人 Handler (Port: 8082)
# ==========================================
class HumanoidSkillHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers['Content-Length'])
        data = json.loads(self.rfile.read(length))
        
        print("\n" + "🤖 "*20)
        print(f"[人形机器人 8082] 收到指令: {data['action']}")
        print(f"参数详情: {data['skill_request']['args']}")
        print("🤖 "*20 + "\n")
        
        self.send_response(200)
        self.send_header('Content-type', 'application/json')
        self.end_headers()
        self.wfile.write(json.dumps({"status": "SUCCESS", "msg": "物品已拾取"}).encode('utf-8'))

    def log_message(self, format, *args): pass

# ==========================================
# 3. 机械臂 Handler (Port: 8083)
# ==========================================
class ArmSkillHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers['Content-Length'])
        data = json.loads(self.rfile.read(length))
        
        print("\n" + "🦾 "*20)
        print(f"[机械臂 8083] 收到指令: {data['action']}")
        print(f"参数详情: {data['skill_request']['args']}")
        print("🦾 "*20 + "\n")
        
        self.send_response(200)
        self.send_header('Content-type', 'application/json')
        self.end_headers()
        self.wfile.write(json.dumps({"status": "SUCCESS", "msg": "组装完成"}).encode('utf-8'))

    def log_message(self, format, *args): pass

# ==========================================
# 启动服务器的辅助函数
# ==========================================
def run_server(port, handler_class, name):
    server_address = ('localhost', port)
    httpd = HTTPServer(server_address, handler_class)
    print(f"✅ {name} 硬件网关已启动 -> http://localhost:{port}")
    httpd.serve_forever()

if __name__ == '__main__':
    print("正在启动所有机器人硬件网关模拟器...\n")
    
    # 使用多线程同时启动 3 个 Server
    threading.Thread(target=run_server, args=(8081, DogSkillHandler, "机器狗"), daemon=True).start()
    threading.Thread(target=run_server, args=(8082, HumanoidSkillHandler, "人形机器人"), daemon=True).start()
    threading.Thread(target=run_server, args=(8083, ArmSkillHandler, "机械臂"), daemon=True).start()
    
    try:
        # 让主线程保持运行
        while True: pass
    except KeyboardInterrupt:
        print("\n关闭所有服务器...")


        