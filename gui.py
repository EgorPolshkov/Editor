import torch  # важно: импорт до PyQt5, чтобы избежать ошибок DLL

import sys
import os
import numpy as np
from PyQt5.QtWidgets import (QApplication, QMainWindow, QScrollArea, QWidget, QVBoxLayout, QHBoxLayout,
                             QLabel, QLineEdit, QPushButton, QComboBox, QTextEdit, QProgressBar,
                             QGroupBox, QFileDialog, QMessageBox, QFrame, QStyle)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QSize
from PyQt5.QtGui import QPixmap, QImage, QIcon, QFont

from main import process_pdf


class ProcessingThread(QThread):
    progress_updated = pyqtSignal(int)
    stage_updated = pyqtSignal(int, str, object)
    log_message = pyqtSignal(str)
    finished_signal = pyqtSignal(bool)
    # Для превью: передаём оригинал первой страницы и очищенную
    preview_ready = pyqtSignal(object, object)

    def __init__(self, params):
        super().__init__()
        self.params = params
        self._is_cancelled = False

    def cancel(self):
        self._is_cancelled = True

    def run(self):
        def report_progress(value):
            if self._is_cancelled:
                return
            self.progress_updated.emit(value)

        def report_stage(percent, name, image):
            if self._is_cancelled:
                return
            self.stage_updated.emit(percent, name, image)

        def report_log(msg):
            if self._is_cancelled:
                return
            self.log_message.emit(msg)

        # Подменяем print для перехвата логов
        original_print = print
        import builtins
        builtins.print = report_log

        # Сохраним первую страницу до и после обработки для превью
        first_original = None
        first_cleaned = None
        
        def capture_preview(page_idx, original_img, cleaned_img):
            nonlocal first_original, first_cleaned
            if page_idx == 0:
                first_original = original_img
                first_cleaned = cleaned_img
        try:
            success = process_pdf(
                input_pdf_path=self.params['input_path'],
                output_pdf_path=self.params['output_path'],
                weights_path=self.params['weights_path'],
                dpi=self.params['dpi'],
                poppler_path=self.params['poppler_path'],
                tile_size=self.params['tile_size'],
                overlap=self.params['overlap'],
                threshold=self.params['threshold'],
                median_kernel=self.params['median_kernel'],
                gaussian_kernel=self.params['gaussian_kernel'],
                sigma=self.params['sigma'],
                progress_callback=report_progress,
                stage_callback=report_stage
            )
            if self._is_cancelled:
                self.finished_signal.emit(False)
                return
            self.finished_signal.emit(success)
            # Если успех, можно загрузить первую страницу для превью из выходного PDF
            if success:
                from pdf2image import convert_from_path
                try:
                    images = convert_from_path(self.params['output_path'], first_page=1, last_page=1,
                                                poppler_path=self.params['poppler_path'])
                    if images:
                        import numpy as np
                        preview_img = np.array(images[0])
                        self.preview_ready.emit(preview_img, None)  # очищенное изображение
                except Exception as e:
                    report_log(f"Не удалось загрузить превью: {e}")
        except Exception as e:
            report_log(f"Ошибка: {e}")
            self.finished_signal.emit(False)
        finally:
            builtins.print = original_print

class ZoomableLabel(QLabel):
    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("background-color: #3B3B3B;")
        self.zoom_factor = 1.0
        self.original_pixmap = None

    def set_pixmap(self, pixmap):
        self.original_pixmap = pixmap
        self.zoom_factor = 1.0
        self.update_zoom()

    def wheelEvent(self, event):
        if self.original_pixmap is None:
            return
        delta = event.angleDelta().y()
        if delta > 0:
            self.zoom_factor *= 1.1
        else:
            self.zoom_factor /= 1.1
        self.zoom_factor = max(0.1, min(5.0, self.zoom_factor))
        self.update_zoom()

    def set_pixmap_keep_zoom(self, pixmap):
        self.original_pixmap = pixmap
        self.update_zoom()   # пересчитывает отображение с текущим zoom_factor

    def update_zoom(self):
        if self.original_pixmap is None:
            return
        if self.zoom_factor == 1.0:
            # Режим "вписать в окно" – масштабируем под размер виджета
            scaled = self.original_pixmap.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.setPixmap(scaled)
            # Не изменяем собственный размер, полагаемся на scroll_area
        else:
            # Увеличенный режим (для тайлов)
            new_w = int(self.original_pixmap.width() * self.zoom_factor)
            new_h = int(self.original_pixmap.height() * self.zoom_factor)
            scaled = self.original_pixmap.scaled(new_w, new_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.setPixmap(scaled)
            self.resize(new_w, new_h)

    def resizeEvent(self, event):
        if self.original_pixmap is not None and self.zoom_factor == 1.0:
            self.update_zoom()
    
    def set_pixmap_preserve_zoom(self, pixmap):
        """Сменить изображение, сохранив текущий коэффициент масштаба"""
        if self.original_pixmap is None:
            self.set_pixmap(pixmap)
            return
        current_zoom = self.zoom_factor
        self.original_pixmap = pixmap
        self.zoom_factor = current_zoom
        self.update_zoom()

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Адаптивная очистка сканов чертежей")
        self.setMinimumSize(1000, 700)

        # Параметры
        self.weights_path = "best_unet.ckpt"  # путь к весам модели (можно добавить выбор)
        self.processing_thread = None
        self.current_preview_pixmap = None
        self.original_preview_pixmap = None   # для переключения исходный/очищенный
        self.showing_original = False

        self.original_pixmap = None    # исходное изображение (до)
        self.cleaned_pixmap = None     # очищенное (после)
        self.showing_original = False  # что сейчас показано (False = очищенное)
        self.saved_original_pixmap = None

        self.init_ui()
        self.apply_styles()

    def init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # Левая панель настроек (#282828)
        left_panel = QFrame()
        left_panel.setObjectName("leftPanel")
        left_panel.setFixedWidth(320)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(15, 15, 15, 15)
        left_layout.setSpacing(12)

        # Заголовок НАСТРОЙКИ
        title_label = QLabel("НАСТРОЙКИ")
        title_label.setObjectName("settingsTitle")
        left_layout.addWidget(title_label)

        # Путь к обрабатываемым файлам
        left_layout.addWidget(QLabel("Путь к обрабатываемому файлу"))
        self.input_edit = QLineEdit()
        self.input_edit.setPlaceholderText("Выберите PDF файл")
        input_row = QHBoxLayout()
        input_row.addWidget(self.input_edit)
        input_btn = QPushButton("...")
        input_btn.setFixedWidth(30)
        input_btn.clicked.connect(self.browse_input)
        input_row.addWidget(input_btn)
        left_layout.addLayout(input_row)

        # Путь сохранения
        left_layout.addWidget(QLabel("Путь сохранения"))
        self.output_edit = QLineEdit()
        self.output_edit.setPlaceholderText("Куда сохранить очищенный PDF")
        output_row = QHBoxLayout()
        output_row.addWidget(self.output_edit)
        output_btn = QPushButton("...")
        output_btn.setFixedWidth(30)
        output_btn.clicked.connect(self.browse_output)
        output_row.addWidget(output_btn)
        left_layout.addLayout(output_row)

        # Путь к Poppler
        left_layout.addWidget(QLabel("Путь к Poppler (bin)"))
        self.poppler_edit = QLineEdit()
        self.poppler_edit.setPlaceholderText("Указать папку bin")
        poppler_row = QHBoxLayout()
        poppler_row.addWidget(self.poppler_edit)
        poppler_btn = QPushButton("...")
        poppler_btn.setFixedWidth(30)
        poppler_btn.clicked.connect(self.browse_poppler)
        poppler_row.addWidget(poppler_btn)
        left_layout.addLayout(poppler_row)

        # DPI
        left_layout.addWidget(QLabel("DPI"))
        self.dpi_combo = QComboBox()
        self.dpi_combo.addItems(["150", "300", "600"])
        self.dpi_combo.setCurrentText("300")
        self.dpi_combo.setMaximumWidth(75)   # уменьшаем ширину
        left_layout.addWidget(self.dpi_combo)

        # Кнопки Play / Stop в ряд
        left_layout.addSpacing(15)
        buttons_layout = QHBoxLayout()
        buttons_layout.setSpacing(20)
        self.play_btn = QPushButton()
        self.play_btn.setObjectName("playBtn")
        self.play_btn.setIcon(self.style().standardIcon(QStyle.SP_MediaPlay))
        self.play_btn.setIconSize(QSize(45, 45))
        self.play_btn.setFixedSize(50, 50)          # квадрат
        self.play_btn.clicked.connect(self.start_processing)
        self.play_btn.setEnabled(False)

        self.stop_btn = QPushButton()
        self.stop_btn.setObjectName("stopBtn")
        self.stop_btn.setIcon(self.style().standardIcon(QStyle.SP_MediaStop))
        self.stop_btn.setIconSize(QSize(45, 45))
        self.stop_btn.setFixedSize(50, 50)          # квадрат
        self.stop_btn.clicked.connect(self.stop_processing)
        self.stop_btn.setEnabled(False)

        buttons_layout.addWidget(self.play_btn)
        buttons_layout.addWidget(self.stop_btn)
        buttons_layout.setAlignment(Qt.AlignCenter)
        left_layout.addLayout(buttons_layout)

        # Прогресс-бар (изначально скрыт)
        self.progress_bar = QProgressBar()
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFormat("%p%")
        self.progress_bar.setVisible(False)
        left_layout.addWidget(self.progress_bar)

        left_layout.addStretch()

        # Лог (окно вывода ошибок, логов)
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(200)
        left_layout.addWidget(self.log_text)

        left_layout.addStretch()
        main_layout.addWidget(left_panel)

        # Правая область: предпросмотр (#3B3B3B)
        right_panel = QFrame()
        right_panel.setObjectName("rightPanel")
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(10, 10, 10, 10)

        # Верхняя панель (левый верхний угол)
        top_bar = QHBoxLayout()
        self.eye_btn = QPushButton()
        self.eye_btn.setObjectName("eyeBtn")
        self.eye_btn.setIcon(self.style().standardIcon(3))
        self.eye_btn.setIconSize(QSize(28, 28))
        self.eye_btn.setFixedSize(40, 40)
        self.eye_btn.setCheckable(True)
        self.eye_btn.setToolTip("Показать исходный / очищенный")
        self.eye_btn.clicked.connect(self.toggle_preview)
        self.eye_btn.setEnabled(False)
        top_bar.addWidget(self.eye_btn)
        top_bar.addStretch()
        right_layout.addLayout(top_bar)

        # Метка для отображения изображения
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setStyleSheet("border: none; background-color: #3B3B3B;")
        self.preview_label = ZoomableLabel()
        scroll_area.setWidget(self.preview_label)
        right_layout.addWidget(scroll_area)

        main_layout.addWidget(right_panel, 1)  # растягивается

        # Связь полей для активации кнопки Play
        self.input_edit.textChanged.connect(self.check_run_enabled)
        self.output_edit.textChanged.connect(self.check_run_enabled)

    def apply_styles(self):
        self.setStyleSheet("""
            QMainWindow {
                background-color: #595959;
            }
            #leftPanel {
                background-color: #595959;
                border: none;
            }
            #rightPanel {
                background-color: #A9A9A9;
                border: none;
            }
            QLabel {
                color: #000000;
                font-size: 12px;
            }
            #settingsTitle {
                font-size: 16px;
                font-weight: bold;
                margin-bottom: 10px;
            }
            QLineEdit, QComboBox {
                background-color: #A9A9A9;
                color: #000000;
                border: 1px solid #555;
                border-radius: 4px;
                padding: 5px;
            }
            QPushButton {
                background-color: #A9A9A9;
                color: #000000;
                border: 1px solid #555;
                border-radius: 4px;
                padding: 4px;
            }
            QPushButton:hover {
                background-color: #4B4B4B;
            }
            #playBtn {
                background-color: #22461B;
                border: none;
                border-radius: 12px;
            }
            #playBtn:hover {
                background-color: #2E5A25;
            }
            #stopBtn {
                background-color: #721111;
                border: none;
                border-radius: 12px;
            }
            #stopBtn:hover {
                background-color: #8F1515;
            }
            #eyeBtn {
                background-color: transparent;
                border: none;
            }
            #eyeBtn:hover {
                background-color: #595959;
                border-radius: 20px;
            }
            #previewLabel {
                background-color: #595959;
                border: 1px solid #555;
            }
            QProgressBar {
                background-color: #A9A9A9;
                color: #000000;
                border: 1px solid #555;
                border-radius: 4px;
                text-align: center;
            }
            QProgressBar::chunk {
                background-color: #22461B;
                border-radius: 4px;
            }
            QTextEdit {
                background-color: #A9A9A9;
                color: #000000;
                border: 1px solid #555;
                border-radius: 4px;
                font-family: monospace;
                font-size: 11px;
            }
        """)

    def load_preview_from_pdf(self, pdf_path):
        try:
            from pdf2image import convert_from_path
            poppler_path = self.poppler_edit.text().strip() or None
            images = convert_from_path(pdf_path, first_page=1, last_page=1, poppler_path=poppler_path)
            if images:
                import numpy as np
                img = np.array(images[0])
                # Конвертация в QPixmap
                if len(img.shape) == 2:
                    h, w = img.shape
                    qimg = QImage(img.data, w, h, w, QImage.Format_Grayscale8)
                else:
                    h, w, ch = img.shape
                    qimg = QImage(img.data, w, h, ch * w, QImage.Format_RGB888)
                pixmap = QPixmap.fromImage(qimg)
                self.original_pixmap = pixmap
                self.cleaned_pixmap = None
                self.showing_original = True
                self.show_preview(pixmap)
                self.eye_btn.setEnabled(False)
        except Exception as e:
            self.append_log(f"Ошибка загрузки превью: {e}")

    def browse_input(self):
        path, _ = QFileDialog.getOpenFileName(self, "Выберите PDF файл", "", "PDF (*.pdf)")
        if path:
            self.input_edit.setText(path)
            self.load_preview_from_pdf(path)

    def browse_output(self):
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить PDF как", "", "PDF (*.pdf)")
        if path:
            if not path.endswith('.pdf'):
                path += '.pdf'
            self.output_edit.setText(path)

    def browse_poppler(self):
        path = QFileDialog.getExistingDirectory(self, "Выберите папку bin Poppler")
        if path:
            self.poppler_edit.setText(path)

    def check_run_enabled(self):
        enabled = bool(self.input_edit.text()) and bool(self.output_edit.text())
        self.play_btn.setEnabled(enabled)

    def start_processing(self):
        # Параметры
        try:
            dpi = int(self.dpi_combo.currentText())
            # Для упрощения используем параметры по умолчанию, можно позже добавить расширенные настройки
            tile_size = 512
            overlap = 64
            threshold = 0.5
            median_kernel = 3
            gaussian_kernel = 3
            sigma = 1.0
        except:
            QMessageBox.warning(self, "Ошибка", "Неверные параметры")
            return

        poppler_path = self.poppler_edit.text().strip() or None

        if hasattr(self, 'preview_label') and self.preview_label.original_pixmap:
            self.saved_original_pixmap = self.preview_label.original_pixmap
        else:
            self.saved_original_pixmap = self.original_pixmap

        params = {
            'input_path': self.input_edit.text(),
            'output_path': self.output_edit.text(),
            'weights_path': self.weights_path,
            'dpi': dpi,
            'poppler_path': poppler_path,
            'tile_size': tile_size,
            'overlap': overlap,
            'threshold': threshold,
            'median_kernel': median_kernel,
            'gaussian_kernel': gaussian_kernel,
            'sigma': sigma,
        }

        self.log_text.clear()
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(True)
        self.play_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.eye_btn.setEnabled(False)
        self.preview_label.setText("Обработка...")

        self.processing_thread = ProcessingThread(params)
        self.processing_thread.stage_updated.connect(self.on_stage_update)
        self.processing_thread.progress_updated.connect(self.update_progress)
        self.processing_thread.log_message.connect(self.append_log)
        self.processing_thread.finished_signal.connect(self.processing_finished)
        self.processing_thread.preview_ready.connect(self.set_preview)
        self.processing_thread.start()

    def stop_processing(self):
        if self.processing_thread and self.processing_thread.isRunning():
            self.processing_thread.cancel()
            self.append_log("Остановка по запросу пользователя...")
            # Отключаем кнопку Stop сразу, чтобы нельзя было нажать повторно
            self.stop_btn.setEnabled(False)
            # Скрываем прогресс-бар
            self.progress_bar.setVisible(False)
            # Восстанавливаем исходный предпросмотр, если он сохранён
            if hasattr(self, 'saved_original_pixmap') and self.saved_original_pixmap is not None:
                self.show_preview(self.saved_original_pixmap)
                self.eye_btn.setEnabled(False)  # пока нет очищенного результата
            elif self.original_pixmap is not None:
                self.show_preview(self.original_pixmap)

    def update_progress(self, value):
        self.progress_bar.setValue(value)
        if value >= 100:
            self.progress_bar.setVisible(False)

    def on_stage_update(self, percent, stage_name, image):
        self.progress_bar.setValue(percent)
        self.append_log(f"[{percent}%] {stage_name}")
        if image is not None and isinstance(image, np.ndarray):
            h, w = image.shape[:2]
            if len(image.shape) == 2:
                qimg = QImage(image.tobytes(), w, h, w, QImage.Format_Grayscale8)
            else:
                # Если изображение цветное (3 канала)
                qimg = QImage(image.tobytes(), w, h, w * 3, QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(qimg)

            # Управление масштабом
            if "Исходный чертёж" in stage_name or "Собранная маска" in stage_name or "Очищенное изображение" in stage_name:
                # Полное изображение – сброс масштаба
                self.preview_label.set_pixmap(pixmap)   # zoom_factor станет 1.0
            elif "тайл" in stage_name:
                # Для тайлов – увеличиваем масштаб (например, в 2.5 раза)
                self.preview_label.zoom_factor = 1.5
                # Используем метод, сохраняющий zoom (должен быть определён в ZoomableLabel)
                self.preview_label.set_pixmap_keep_zoom(pixmap)
            else:
                self.preview_label.set_pixmap(pixmap)
            
            QApplication.processEvents()

    def append_log(self, msg):
        self.log_text.append(msg)
        scroll = self.log_text.verticalScrollBar()
        scroll.setValue(scroll.maximum())

    def processing_finished(self, success):
        self.stop_btn.setEnabled(False)
        self.play_btn.setEnabled(True)
        self.progress_bar.setVisible(False)
        if success:
            self.append_log("Обработка завершена успешно.")
            # Превью уже установлено через сигнал preview_ready
        else:
            self.append_log("Обработка прервана или ошибка.")
            # Восстанавливаем исходное изображение (если оно было)
            if hasattr(self, 'saved_original_pixmap') and self.saved_original_pixmap is not None:
                self.show_preview(self.saved_original_pixmap)
            elif self.original_pixmap is not None:
                self.show_preview(self.original_pixmap)
            self.eye_btn.setEnabled(False)
        self.processing_thread = None

    def set_preview(self, cleaned_img, _=None):
        """Принимает очищенное изображение (numpy) и показывает его"""
        if cleaned_img is None:
            return
        import numpy as np
        # Конвертация в QPixmap
        if len(cleaned_img.shape) == 2:
            h, w = cleaned_img.shape
            qimg = QImage(cleaned_img.data, w, h, w, QImage.Format_Grayscale8)
        else:
            h, w, ch = cleaned_img.shape
            qimg = QImage(cleaned_img.data, w, h, ch * w, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg)
        self.cleaned_pixmap = pixmap
        self.showing_original = False
        self.show_preview(pixmap)
        self.eye_btn.setEnabled(True)
        self.eye_btn.setChecked(False)

    def show_preview(self, pixmap, keep_zoom=False):
        if pixmap is None:
            return
        if keep_zoom:
            self.preview_label.set_pixmap_preserve_zoom(pixmap)
        else:
            self.preview_label.set_pixmap(pixmap)
        self.current_preview_pixmap = pixmap

    def toggle_preview(self):
        if self.eye_btn.isChecked():
            if self.original_pixmap is not None:
                self.show_preview(self.original_pixmap, keep_zoom=True)
                self.showing_original = True
        else:
            if self.cleaned_pixmap is not None:
                self.show_preview(self.cleaned_pixmap, keep_zoom=True)
                self.showing_original = False


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())