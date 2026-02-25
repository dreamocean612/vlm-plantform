import json
from http.server import BaseHTTPRequestHandler, HTTPServer

class HumanoidSkillHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers['Content-Length'])
        data = json.loads(self.rfile.read(length))
        
        print("\n" + "="*40)
        print(f"🤖 [人形机器人硬件端] 收到执行请求！")
        print(f"👉 动作: {data['action']}")
        print(f"👉 拾取目标: {data['skill_request']['args']['item_name']}")
        print("="*40 + "\n")
        
        self.send_response(200)
        self.send_header('Content-type', 'application/json')
        self.end_headers()
        response = {"status": "SUCCESS", "grip_force": "20N", "msg": "物品已拿稳"}
        self.wfile.write(json.dumps(response).encode('utf-8'))

if __name__ == '__main__':
    print("🤖 人形机器人 Skill Server 已启动 (Port: 8082)...")
    HTTPServer(('localhost', 8082), HumanoidSkillHandler).serve_forever()