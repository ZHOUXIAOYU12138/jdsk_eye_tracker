# -*- coding: utf-8 -*-
"""
眼动轮盘组件
"""

import math
from PySide6.QtWidgets import QWidget
from PySide6.QtCore import Qt, Signal, QPointF, QRectF
from PySide6.QtGui import (QPainter, QPen, QColor, QBrush, QRadialGradient, 
                           QLinearGradient, QPainterPath, QFont, QFontMetrics)


class EyeWheel(QWidget):
    """眼动轮盘"""
    
    # 信号
    segment_hovered = Signal(object)  # 悬停的段 (dict or None)
    segment_clicked = Signal(object)  # 点击的段
    center_clicked = Signal()         # 点击中心
    
    # 主菜单配置
    MAIN_MENU = [
        {'id': 0, 'lbl': '标点', 's': 315, 'e': 360, 'lines': ['， 。', '？ ！'],
         'items': ['，', '。', '？', '！', '……', '、'], 'pinyin': False},
        {'id': 1, 'lbl': 'A-E', 's': 0, 'e': 45, 'lines': ['A B C D E'],
         'items': ['A', 'B', 'C', 'D', 'E'], 'pinyin': True},
        {'id': 2, 'lbl': '控制', 's': 45, 'e': 90, 'lines': ['删除 联想', '朗读 问AI'],
         'items': [{'lbl': '删除', 'fn': 'delete'}, {'lbl': '清除', 'fn': 'clear'},
                   {'lbl': '朗读', 'fn': 'speak'}, {'lbl': '空格', 'fn': 'space'},
                   {'lbl': '联想词', 'fn': 'candidates'}, {'lbl': '问AI', 'fn': 'ask_ai'}], 'pinyin': False},
        {'id': 3, 'lbl': 'F-J', 's': 90, 'e': 135, 'lines': ['F G H I J'],
         'items': ['F', 'G', 'H', 'I', 'J'], 'pinyin': True},
        {'id': 4, 'lbl': 'K-O', 's': 135, 'e': 180, 'lines': ['K L M N O'],
         'items': ['K', 'L', 'M', 'N', 'O'], 'pinyin': True},
        {'id': 5, 'lbl': 'P-T', 's': 180, 'e': 225, 'lines': ['P Q R S T'],
         'items': ['P', 'Q', 'R', 'S', 'T'], 'pinyin': True},
        {'id': 6, 'lbl': 'U-Z', 's': 225, 'e': 270, 'lines': ['U V W X Y Z'],
         'items': ['U', 'V', 'W', 'X', 'Y', 'Z'], 'pinyin': True},
        {'id': 7, 'lbl': '常用词', 's': 270, 'e': 315, 'lines': ['你好  谢谢', '是的  不是'],
         'items': ['你好', '谢谢', '是的', '不是', '好的', '再见'], 'pinyin': False},
    ]
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(640, 640)
        self.setMouseTracking(True)
        
        # 几何参数
        self.cx = 320
        self.cy = 320
        self.r1 = 78   
        self.r2 = 290  
        self.r_div = 195  
        self.gap = 1.2  
        
        # 状态
        self.mode = 'main'  # 'main' or 'sub'
        self.parent_seg = None
        self.segments = self.MAIN_MENU.copy()
        self.hovered_id = None
        self.center_hovered = False
        
        # 眼动点位置
        self.gaze_x = None
        self.gaze_y = None
        self.gaze_visible = False
        
        # 校准目标点
        self.calib_target_x = None
        self.calib_target_y = None
        
    def _angle_to_rad(self, deg):
        """角度转弧度 (0度在上方)"""
        return math.radians(deg - 90)
        
    def _point_at(self, r, deg):
        """极坐标转笛卡尔坐标"""
        rad = self._angle_to_rad(deg)
        return QPointF(self.cx + r * math.cos(rad), self.cy + r * math.sin(rad))
        
    def _mid_angle(self, s, e):
        """计算中间角度"""
        if s < e:
            return (s + e) / 2
        return ((s + e + 360) / 2) % 360
        
    def _hit_segment(self, x, y):
        """检测点击的扇区"""
        dx, dy = x - self.cx, y - self.cy
        dist = math.hypot(dx, dy)
        if dist < self.r1 or dist > self.r2:
            return None
        angle = math.degrees(math.atan2(dy, dx)) + 90
        if angle < 0:
            angle += 360
        if angle >= 360:
            angle -= 360
        for seg in self.segments:
            s, e = seg['s'], seg['e']
            if s < e:
                if s <= angle < e:
                    return seg
            else:  # 跨越 0 度
                if angle >= s or angle < e:
                    return seg
        return None
        
    def _in_center(self, x, y):
        """检测是否在中心区域"""
        return math.hypot(x - self.cx, y - self.cy) < self.r1
        
    def _build_sub_menu(self, parent):
        """构建子菜单"""
        items = list(parent.get('items', [])) + [{'lbl': '← 返回', 'isBack': True}]
        step = 360 / len(items)
        segs = []
        for i, item in enumerate(items):
            is_str = isinstance(item, str)
            segs.append({
                'id': i,
                'lbl': item if is_str else item['lbl'],
                's': i * step,
                'e': (i + 1) * step,
                'subItem': True,
                'isBack': not is_str and item.get('isBack', False),
                'inputChar': item if is_str else None,
                'fn': item.get('fn') if not is_str else None,
                'pinyin': parent.get('pinyin', False)
            })
        return segs
        
    def go_main(self):
        """返回主菜单"""
        self.mode = 'main'
        self.parent_seg = None
        self.segments = self.MAIN_MENU.copy()
        self.hovered_id = None
        self.update()
        
    def go_sub(self, parent_seg):
        """进入子菜单"""
        self.mode = 'sub'
        self.parent_seg = parent_seg
        self.segments = self._build_sub_menu(parent_seg)
        self.hovered_id = None
        self.update()
        
    def set_gaze(self, x, y, visible=True):
        """设置眼动点位置 (轮盘坐标系)"""
        self.gaze_x = x
        self.gaze_y = y
        self.gaze_visible = visible
        
        # 检测悬停
        if visible:
            seg = self._hit_segment(x, y)
            new_id = seg['id'] if seg else None
            if new_id != self.hovered_id:
                self.hovered_id = new_id
                self.segment_hovered.emit(seg)
            self.center_hovered = self._in_center(x, y)
        else:
            if self.hovered_id is not None:
                self.hovered_id = None
                self.segment_hovered.emit(None)
            self.center_hovered = False
            
        self.update()

    def set_calib_target(self, x, y):
        """设置校准目标点"""
        self.calib_target_x = x
        self.calib_target_y = y
        self.update()
        
    def trigger_click(self, x=None, y=None):
        """触发点击"""
        if x is None:
            x = self.gaze_x or self.cx
        if y is None:
            y = self.gaze_y or self.cy
            
        if self._in_center(x, y):
            self.center_clicked.emit()
            if self.mode == 'sub':
                self.go_main()
            return
            
        seg = self._hit_segment(x, y)
        if seg:
            is_main_mode = (self.mode == 'main')
            self.segment_clicked.emit(seg)
            if is_main_mode:
                self.go_sub(seg)
                
    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.trigger_click(event.position().x(), event.position().y())
            
    def mouseMoveEvent(self, event):
        x, y = event.position().x(), event.position().y()
        seg = self._hit_segment(x, y)
        new_id = seg['id'] if seg else None
        if new_id != self.hovered_id:
            self.hovered_id = new_id
            self.segment_hovered.emit(seg)
        self.center_hovered = self._in_center(x, y)
        self.update()
        
    def leaveEvent(self, event):
        self.hovered_id = None
        self.center_hovered = False
        self.segment_hovered.emit(None)
        self.update()
        
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        
        # 绘制扇区
        for seg in self.segments:
            self._draw_segment(painter, seg)
            
        # 绘制中心
        self._draw_center(painter)
        
        # 绘制眼动点
        if self.gaze_visible and self.gaze_x is not None:
            self._draw_gaze(painter)

        # 绘制校准目标点
        if self.calib_target_x is not None and self.calib_target_y is not None:
            self._draw_calib_target(painter)
            
    def _draw_segment(self, painter, seg):
        """绘制扇区"""
        s, e = seg['s'], seg['e']
        mid = self._mid_angle(s, e)
        is_hovered = seg['id'] == self.hovered_id
        is_sub = seg.get('subItem', False)
        
        # 扇区路径
        path = QPainterPath()
        gap_rad = self.gap
        s_rad = self._angle_to_rad(s + gap_rad)
        e_rad = self._angle_to_rad(e - gap_rad)
        
        # 外弧起点
        path.moveTo(self.cx + self.r1 * math.cos(s_rad), self.cy + self.r1 * math.sin(s_rad))
        
        # 内弧
        rect_inner = QRectF(self.cx - self.r1, self.cy - self.r1, self.r1 * 2, self.r1 * 2)
        span = e - s - 2 * gap_rad
        path.arcTo(rect_inner, -(s + gap_rad - 90), -span)
        
        # 连接到外弧
        path.lineTo(self.cx + self.r2 * math.cos(e_rad), self.cy + self.r2 * math.sin(e_rad))
        
        # 外弧
        rect_outer = QRectF(self.cx - self.r2, self.cy - self.r2, self.r2 * 2, self.r2 * 2)
        path.arcTo(rect_outer, -(e - gap_rad - 90), span)
        
        path.closeSubpath()
        
        # 填充
        if is_hovered:
            painter.fillPath(path, QBrush(QColor(0, 50, 70, 153)))
        else:
            painter.fillPath(path, QBrush(QColor(6, 16, 32, 178)))
            
        # 边框
        pen_color = QColor(0, 230, 245, 217) if is_hovered else QColor(0, 220, 240, 140)
        pen_width = 2.2 if is_hovered else 1.5
        painter.setPen(QPen(pen_color, pen_width))
        painter.drawPath(path)
        
        # 分隔线
        if not is_sub:
            painter.setPen(QPen(QColor(0, 220, 240, 89), 1))
            p1 = self._point_at(self.r_div, s + gap_rad)
            p2 = self._point_at(self.r_div, e - gap_rad)
            
            div_path = QPainterPath()
            div_path.moveTo(p1)
            rect_div = QRectF(self.cx - self.r_div, self.cy - self.r_div, self.r_div * 2, self.r_div * 2)
            div_path.arcTo(rect_div, -(s + gap_rad - 90), -(span))
            painter.drawPath(div_path)
            
        # 文字
        painter.setPen(QPen(QColor(255, 255, 255)))
        
        if not is_sub:
            # 标签 (外圈)
            lbl_r = (self.r_div + self.r2) / 2
            lbl_pt = self._point_at(lbl_r, mid)
            
            font = QFont("Microsoft YaHei", 12, QFont.Weight.Bold)
            painter.setFont(font)
            
            painter.save()
            painter.translate(lbl_pt)
            rot = mid
            if mid > 90 and mid <= 270:
                rot -= 180
            painter.rotate(rot)
            
            fm = QFontMetrics(font)
            text = seg['lbl']
            rect = fm.boundingRect(text)
            painter.drawText(-rect.width() / 2, rect.height() / 4, text)
            painter.restore()
            
            # 内容 (内圈)
            body_r = (self.r1 + self.r_div) / 2
            body_pt = self._point_at(body_r, mid)
            lines = seg.get('lines', [])
            
            font = QFont("Microsoft YaHei", 10, QFont.Weight.Bold)
            painter.setFont(font)
            fm = QFontMetrics(font)
            line_h = 16
            
            painter.save()
            painter.translate(body_pt)
            if mid > 90 and mid <= 270:
                painter.rotate(mid - 180)
            else:
                painter.rotate(mid)
                
            total_h = len(lines) * line_h
            for i, line in enumerate(lines):
                y = -total_h / 2 + i * line_h + line_h / 2
                rect = fm.boundingRect(line)
                painter.drawText(-rect.width() / 2, y + rect.height() / 4, line)
            painter.restore()
            
        else:
            # 子菜单项
            c_r = (self.r1 + self.r2) / 2
            c_pt = self._point_at(c_r, mid)
            
            text = seg['lbl']
            font_size = 16 if len(text) <= 2 else 13
            font = QFont("Microsoft YaHei", font_size, QFont.Weight.Bold)
            painter.setFont(font)
            fm = QFontMetrics(font)
            
            painter.save()
            painter.translate(c_pt)
            rot = mid
            if mid > 90 and mid <= 270:
                rot -= 180
            painter.rotate(rot)
            
            rect = fm.boundingRect(text)
            painter.drawText(-rect.width() / 2, rect.height() / 4, text)
            painter.restore()
            
        # 分隔线
        painter.setPen(QPen(QColor(0, 220, 240, 102), 1))
        p1 = self._point_at(self.r1, s + gap_rad)
        p2 = self._point_at(self.r2, s + gap_rad)
        painter.drawLine(p1, p2)
        
    def _draw_center(self, painter):
        """绘制中心区域"""
        # 外圈
        gradient = QRadialGradient(self.cx, self.cy, self.r1)
        gradient.setColorAt(0, QColor(8, 18, 36))
        gradient.setColorAt(1, QColor(4, 10, 22))
        painter.setBrush(QBrush(gradient))
        
        pen_color = QColor(0, 229, 245, 230) if self.center_hovered else QColor(0, 220, 240, 153)
        pen_width = 2.5 if self.center_hovered else 1.8
        painter.setPen(QPen(pen_color, pen_width))
        painter.drawEllipse(QPointF(self.cx, self.cy), self.r1, self.r1)
        
        # 内圈
        painter.setPen(QPen(QColor(0, 220, 240, 46), 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(QPointF(self.cx, self.cy), self.r1 * 0.9, self.r1 * 0.9)
        
        # 文字
        painter.setPen(QPen(QColor(255, 255, 255)))
        
        # 星星
        font = QFont("Microsoft YaHei", 12)
        painter.setFont(font)
        painter.drawText(QRectF(self.cx - 50, self.cy - 40, 100, 20),
                        Qt.AlignmentFlag.AlignCenter, "★")
        
        # 主标题
        if self.mode == 'main':
            font = QFont("Microsoft YaHei", 16, QFont.Weight.Bold)
            painter.setFont(font)
            painter.drawText(QRectF(self.cx - 60, self.cy - 15, 120, 30),
                            Qt.AlignmentFlag.AlignCenter, "主菜单")
                            
            if self.hovered_id is not None:
                seg = next((s for s in self.segments if s['id'] == self.hovered_id), None)
                if seg:
                    font = QFont("Microsoft YaHei", 10)
                    painter.setFont(font)
                    painter.drawText(QRectF(self.cx - 60, self.cy + 10, 120, 20),
                                    Qt.AlignmentFlag.AlignCenter, seg['lbl'])
                    painter.drawText(QRectF(self.cx - 60, self.cy + 25, 120, 20),
                                    Qt.AlignmentFlag.AlignCenter, "点击进入")
        else:
            font = QFont("Microsoft YaHei", 14, QFont.Weight.Bold)
            painter.setFont(font)
            if self.parent_seg:
                painter.drawText(QRectF(self.cx - 60, self.cy - 15, 120, 25),
                                Qt.AlignmentFlag.AlignCenter, self.parent_seg['lbl'])
                                
            font = QFont("Microsoft YaHei", 9)
            painter.setFont(font)
            painter.drawText(QRectF(self.cx - 60, self.cy + 10, 120, 20),
                            Qt.AlignmentFlag.AlignCenter, "点击中心返回")
                            
    def _draw_gaze(self, painter):
        """绘制眼动点"""
        x, y = self.gaze_x, self.gaze_y
        
        # 限制在轮盘范围内
        dx, dy = x - self.cx, y - self.cy
        dist = math.hypot(dx, dy)
        if dist > self.r2:
            x = self.cx + dx / dist * self.r2
            y = self.cy + dy / dist * self.r2
        elif dist < self.r1:
            if dist > 0:
                x = self.cx + dx / dist * self.r1
                y = self.cy + dy / dist * self.r1
            else:
                y = self.cy - self.r1
                
        # 光晕
        gradient = QRadialGradient(x, y, 10)
        gradient.setColorAt(0, QColor(255, 50, 60, 46))
        gradient.setColorAt(1, QColor(255, 50, 60, 0))
        painter.setBrush(QBrush(gradient))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(x, y), 10, 10)
        
        # 中心点
        painter.setBrush(QBrush(QColor(232, 48, 48, 230)))
        painter.drawEllipse(QPointF(x, y), 4.5, 4.5)

    def _draw_calib_target(self, painter):
        """绘制校准目标点"""
        x, y = self.calib_target_x, self.calib_target_y
        
        # 绘制黄色外圈光晕
        gradient = QRadialGradient(x, y, 20)
        gradient.setColorAt(0, QColor(255, 255, 0, 150))
        gradient.setColorAt(1, QColor(255, 255, 0, 0))
        painter.setBrush(QBrush(gradient))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(x, y), 20, 20)
        
        # 绘制中心实心黄点
        painter.setBrush(QBrush(QColor(255, 255, 0, 255)))
        painter.setPen(QPen(QColor(255, 255, 255, 200), 2))
        painter.drawEllipse(QPointF(x, y), 8, 8)