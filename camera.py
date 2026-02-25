import cv2

# ==========================================
# ⚙️ 关键配置：在这里修改你要测试的摄像头源
# ==========================================
# 选项 A: 测试直接插在电脑上的 USB 摄像头（填数字 0, 1, 2...）
camera_source = 4

# 选项 B: 测试机械臂/控制箱上的网络摄像头（取消下面这行的注释，并填入实际的 URL）
# camera_source = "http://192.168.5.1:8080/?action=stream" 
# camera_source = "rtsp://192.168.5.1:8554/live"
# ==========================================

print(f"正在尝试连接摄像头: {camera_source} ...")

# 初始化摄像头
cap = cv2.VideoCapture(camera_source)

# 检查是否成功打开
if not cap.isOpened():
    print("❌ 无法打开摄像头！请排查以下几点：")
    print("   1. 摄像头是否已经插紧并通电？")
    print("   2. 如果是 USB 摄像头，尝试把 camera_source 改成 1 或 2 再运行一次。")
    print("   3. 如果是网络视频流，请检查 IP 地址和格式是否正确，并确保电脑和机械臂在同一局域网内。")
    exit()

print("✅ 摄像头连接成功！正在打开实时画面...")
print("💡 提示：请确保光标点在弹出的视频窗口上，然后按下键盘上的英文 'q' 键即可关闭并退出。")

while True:
    # 读取最新的一帧画面
    ret, frame = cap.read()
    
    if not ret:
        print("❌ 无法获取画面帧（数据流中断），退出测试。")
        break
        
    # 在窗口中显示画面
    cv2.imshow("Camera Test (Press 'q' to exit)", frame)
    
    # 刷新窗口，并检测是否按下了 'q' 键
    # waitKey(1) 意味着等待 1 毫秒，如果有按键则返回按键的 ASCII 码
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("🛑 测试结束，正在关闭摄像头...")
        break

# 释放摄像头资源并销毁所有窗口
cap.release()
cv2.destroyAllWindows()
print("👋 资源已安全释放。")