import json
from http.server import BaseHTTPRequestHandler, HTTPServer

class ArmSkillHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers['Content-Length'])
        data = json.loads(self.rfile.read(length))
        args = data.get("skill_request", {}).get("args", {})
        target_name = args.get("target_name", "current_object")
        
        print("\n" + "="*40)
        print(f"🦾 [机械臂硬件端] 收到执行请求！")
        print(f"👉 动作: {data['action']}")
        print(f"👉 检测目标: {target_name}")
        print("="*40 + "\n")
        
        self.send_response(200)
        self.send_header('Content-type', 'application/json')
        self.end_headers()
        response = {"status": "SUCCESS", "confidence": 0.95, "msg": "缺陷检测完成"}
        self.wfile.write(json.dumps(response).encode('utf-8'))

if __name__ == '__main__':
    print("🦾 机械臂 Skill Server 已启动 (Port: 8083)...")
    HTTPServer(('localhost', 8083), ArmSkillHandler).serve_forever()
