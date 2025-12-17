使用`ultralytics`库  深度学习yolov8模型训练垃圾检测数据集  建立深度学习基于YOLOv8的垃圾分类检测系统，对可回收垃圾 厨余垃圾 其他垃圾等进行检测分类
@[toc]
以下文字及代码仅供参考学习。

如何建立基于YOLOv8深度学习的垃圾分类检测系统![](https://i-blog.csdnimg.cn/direct/69d227b8cd064d41b57e73d04fc70d32.png)



来对图片，视频，摄像头进行识别
 4 # Classes names: ['recyclable waste','hazardous waste','kitchen waste','other waste']
基于YOLOv8构建一个垃圾分类检测系统，我们可以使用`ultralytics`库，这是一个官方支持的YOLOv8实现。以下是一个详细的指南，包括数据准备、模型训练、推理和界面构建。

代码示例，仅供参考
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/37c70795107842b9aaa1e57ca375eae8.png)

### 1. 环境设置

首先，确保安装了必要的库：

```bash
pip install ultralytics opencv-python-headless numpy pandas matplotlib PyQt5
```

### 2. 数据准备

，我们需要创建YOLO格式的数据集配置文件（`.yaml`）。假设同学你的数据集结构如下：

```
E:\MyCVProgram\GarbageDetection\datasets\GarbageSorting\
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

创建一个名为`garbage.yaml`的文件，内容如下：

```yaml
# Train/val/test sets as 1) dir: path/to/imgs, 2) file: path/to/imgs.txt, or 3) list: [path/to/imgs1, path/to/imgs2, ..]
path: E:\MyCVProgram\GarbageDetection\datasets\GarbageSorting  # dataset root dir
train: images/train  # train images (relative to 'path') 128 images
val: images/val  # val images (relative to 'path') 128 images
test: images/test  # test images (optional)

# Classes
nc: 4  # number of classes
names: ['recyclable waste', 'hazardous waste', 'kitchen waste', 'other waste']  # class names
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/cc19f5b2d3ab471fa1e82a267dc64adb.png)

### 3. 模型训练

使用`ultralytics`库进行模型训练：

```python
from ultralytics import YOLO

# Load a model
model = YOLO('yolov8n.yaml')  # build a new model from scratch
model = YOLO('yolov8n.pt')  # load a pretrained model (recommended for training)

# Use the model
results = model.train(data='garbage.yaml', epochs=100, imgsz=640)
```

### 4. 推理代码

编写推理代码来检测图片、视频或摄像头输入：

```python
import cv2
from ultralytics import YOLO

# Load the trained model
model = YOLO('runs/detect/train/weights/best.pt')

def detect_image(image_path):
    results = model(image_path)
    for result in results:
        boxes = result.boxes
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            label = model.names[int(box.cls[0])]
            confidence = float(box.conf[0])
            print(f"Detected {label} with confidence {confidence:.2f} at position ({x1}, {y1}) - ({x2}, {y2})")

def detect_video(video_path):
    cap = cv2.VideoCapture(video_path)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        results = model(frame)
        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                label = model.names[int(box.cls[0])]
                confidence = float(box.conf[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"{label}: {confidence:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.imshow('Frame', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

def detect_camera(camera_index=0):
    cap = cv2.VideoCapture(camera_index)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        results = model(frame)
        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                label = model.names[int(box.cls[0])]
                confidence = float(box.conf[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"{label}: {confidence:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.imshow('Camera', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()
```

### 5. 界面构建

使用PyQt5构建一个简单的GUI界面：

```python
import sys
from PyQt5.QtWidgets import QApplication, QMainWindow, QPushButton, QVBoxLayout, QWidget, QFileDialog, QLabel, QTextEdit, QComboBox, QLineEdit
from PyQt5.QtGui import QPixmap
from PyQt5.QtCore import Qt

class GarbageDetectionApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.initUI()

    def initUI(self):
        self.setWindowTitle('基于YOLOv8深度学习的垃圾分类检测系统')
        self.setGeometry(100, 100, 800, 600)

        central_widget = QWidget()
        layout = QVBoxLayout()

        self.image_label = QLabel(self)
        layout.addWidget(self.image_label)

        self.load_button = QPushButton('选择图片', self)
        self.load_button.clicked.connect(self.load_image)
        layout.addWidget(self.load_button)

        self.video_button = QPushButton('选择视频', self)
        self.video_button.clicked.connect(self.load_video)
        layout.addWidget(self.video_button)

        self.camera_button = QPushButton('开启摄像头', self)
        self.camera_button.clicked.connect(self.start_camera)
        layout.addWidget(self.camera_button)

        self.result_text = QTextEdit(self)
        layout.addWidget(self.result_text)

        central_widget.setLayout(layout)
        self.setCentralWidget(central_widget)

    def load_image(self):
        options = QFileDialog.Options()
        file_name, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Images (*.png *.xpm *.jpg *.bmp);;All Files (*)", options=options)
        if file_name:
            pixmap = QPixmap(file_name)
            self.image_label.setPixmap(pixmap.scaled(self.image_label.size(), Qt.KeepAspectRatio))
            self.detect_image(file_name)

    def load_video(self):
        options = QFileDialog.Options()
        file_name, _ = QFileDialog.getOpenFileName(self, "选择视频", "", "Videos (*.mp4 *.avi);;All Files (*)", options=options)
        if file_name:
            self.detect_video(file_name)

    def start_camera(self):
        self.detect_camera()

    def detect_image(self, image_path):
        detect_image(image_path)
        self.result_text.append(f"检测结果：{image_path}")

    def detect_video(self, video_path):
        detect_video(video_path)
        self.result_text.append(f"检测结果：{video_path}")

    def detect_camera(self):
        detect_camera()
        self.result_text.append("检测结果：摄像头")

if __name__ == '__main__':
    app = QApplication(sys.argv)
    ex = GarbageDetectionApp()
    ex.show()
    sys.exit(app.exec_())
```

### 注意事项

- **数据标注**：确保你的数据集已经正确标注，并且标签文件位于正确的目录下。
- **模型优化**：根据实际需求调整模型参数，如学习率、批次大小等。
- **硬件要求**：训练和推理过程可能需要较长时间，建议在具有足够GPU资源的设备上运行。

基于YOLOv8的垃圾分类检测系统，并通过图形界面进行操作。

以上文字及代码仅供参考学习，。
