# -*- coding: utf-8 -*-
"""
全局样式和颜色定义
"""

# 颜色定义
COLORS = {
    'bg_dark': '#080c18',
    'bg_panel': 'rgba(6, 14, 28, 0.92)',
    'bg_panel_solid': '#060e1c',
    'cyan': '#00e5f5',
    'cyan_dim': 'rgba(0, 200, 220, 0.55)',
    'cyan_glow': 'rgba(0, 229, 245, 0.4)',
    'white': '#ffffff',
    'white_dim': 'rgba(255, 255, 255, 0.5)',
    'red': '#e83030',
    'green': '#00ff00',
    'yellow': '#ffc800',
    'border': 'rgba(0, 200, 220, 0.22)',
}

# 主窗口样式
MAIN_WINDOW_STYLE = """
QMainWindow {
    background-color: #080c18;
}
"""

# 面板样式
PANEL_STYLE = """
QFrame.panel {
    background-color: rgba(6, 14, 28, 0.92);
    border: 1px solid rgba(0, 200, 220, 0.22);
    border-radius: 14px;
}
"""

# 标题样式
HEADER_STYLE = """
QFrame#header {
    background-color: rgba(4, 10, 22, 0.85);
    border-bottom: 1px solid rgba(0, 200, 220, 0.3);
}
QLabel#sysTitle {
    color: #00e5f5;
    font-size: 16px;
    font-weight: bold;
    letter-spacing: 2px;
}
QLabel.headerStatus {
    color: #ffffff;
    font-size: 13px;
    font-family: 'Courier New', monospace;
}
"""

# 面板头部样式
PANEL_HEAD_STYLE = """
QLabel.panelHead {
    color: #ffffff;
    font-size: 13px;
    font-weight: bold;
    letter-spacing: 1px;
    padding: 10px 14px 6px;
}
"""

# 输入框样式
INPUT_BOX_STYLE = """
QFrame#inputBox {
    background-color: rgba(6, 14, 28, 0.95);
    border: 2px solid rgba(0, 229, 245, 0.4);
    border-radius: 16px;
}
QLabel#inputLabel {
    color: #00e5f5;
    font-size: 13px;
    font-weight: bold;
    letter-spacing: 2px;
}
QLabel#inputText {
    color: #ffffff;
    font-size: 26px;
    font-weight: bold;
    letter-spacing: 1px;
}
"""

# 候选栏样式
CANDIDATE_STYLE = """
QFrame#candidateBar {
    background-color: rgba(0, 12, 22, 0.5);
    border: 1px solid rgba(0, 200, 220, 0.12);
    border-radius: 8px;
    padding: 6px 8px;
}
QPushButton.candItem {
    background-color: rgba(0, 200, 220, 0.05);
    border: 1.5px solid rgba(0, 200, 220, 0.18);
    border-radius: 6px;
    color: #aaaaaa;
    font-size: 18px;
    padding: 4px 14px;
}
QPushButton.candItem:hover {
    background-color: rgba(0, 200, 220, 0.1);
    color: #ffffff;
}
QPushButton.candItem.active {
    background-color: rgba(0, 229, 245, 0.22);
    border-color: #00e5f5;
    color: #00e5f5;
}
"""

# 状态行样式
STATUS_STYLE = """
QLabel.statusItem {
    color: #ffffff;
    font-size: 12px;
    font-weight: bold;
}
QLabel.statusEmphasis {
    color: #00e5f5;
    font-weight: bold;
}
"""

# 用户面板样式
USER_PANEL_STYLE = """
QLabel.userName {
    color: #ffffff;
    font-size: 16px;
    letter-spacing: 1px;
}
QLabel.userRole {
    color: #00e5f5;
    background-color: rgba(0, 229, 245, 0.15);
    padding: 2px 6px;
    border-radius: 4px;
    font-size: 11px;
}
QFrame.statRow {
    background-color: rgba(0, 12, 22, 0.5);
    border: 1px solid rgba(0, 200, 220, 0.1);
    border-radius: 6px;
    padding: 8px 10px;
}
QLabel.statLabel {
    color: #ffffff;
    font-size: 12px;
}
QLabel.statVal {
    color: #00e5f5;
    font-family: 'Courier New', monospace;
    font-size: 14px;
}
"""