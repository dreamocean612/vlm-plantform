import json
from http.server import BaseHTTPRequestHandler, HTTPServer

class DogSkillHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers['Content-Length'])
        data = json.loads(self.rfile.read(length))
        
        print("\n" + "="*40)
        print(f"🐶 [机器狗硬件端] 收到执行请求！")
        print(f"👉 动作: {data['action']}")
        print(f"👉 目标地点: {data['skill_request']['args']['location_name']}")
        print("="*40 + "\n")
        
        self.send_response(200)
        self.send_header('Content-type', 'application/json')
        self.end_headers()
        # 返回给主程序的响应
        response = {"status": "SUCCESS", "dog_battery": "85%", "msg": "已到达目标地点"}
        self.wfile.write(json.dumps(response).encode('utf-8'))

if __name__ == '__main__':
    print("🐶 机器狗 Skill Server 已启动 (Port: 8081)...")
    HTTPServer(('localhost', 8081), DogSkillHandler).serve_forever()