import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import json
from datetime import date

st.set_page_config(page_title="大学生健康管理与体测提升系统", page_icon="🏃", layout="wide")

APP_BUILD = "CARD_HOME_20261215_SHARED_PROFILE_V3"  # 用于确认浏览器运行的是本次修改版
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROFILE_FILE = os.path.join(BASE_DIR, "user_profile.json")
DAILY_LOG_FILE = os.path.join(BASE_DIR, "daily_logs.json")
TEST_HISTORY_FILE = os.path.join(BASE_DIR, "test_history.json")
PROFILE_WIDGET_KEYS = [
    "sex", "year_group", "age", "height", "weight",
    "diet_pattern", "breakfast", "protein", "vegetables", "diet_style", "budget",
    "exercise_days", "exercise_minutes", "training_experience", "available_days",
    "lung", "run50", "sit_reach", "jump",
    "strength_male", "strength_female", "endurance_male", "endurance_female",
]

def load_saved_profile():
    """读取本机保存的首次档案；不存在或损坏时返回空字典。"""
    try:
        with open(PROFILE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}

def save_profile(data):
    """将当前个人档案保存到程序目录，供下次启动继续使用。"""
    temp_file = PROFILE_FILE + ".tmp"
    with open(temp_file, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(temp_file, PROFILE_FILE)

def collect_profile_from_state():
    """从Streamlit会话收集已填写字段；允许保存未完成的草稿。"""
    keys = PROFILE_WIDGET_KEYS + ["strength", "endurance"]
    return {key: st.session_state.get(key) for key in keys}

def autosave_profile_draft():
    """有任何录入内容时自动保存草稿，避免切换页面后丢失。"""
    data = collect_profile_from_state()
    if any(value is not None for value in data.values()):
        save_profile(data)

def load_records(path):
    """读取本机持久化记录；文件不存在时返回空列表。"""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return []

def save_records(path, records):
    """将打卡或复测记录保存到本机项目目录。"""
    temp_file = path + ".tmp"
    with open(temp_file, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    os.replace(temp_file, path)

st.markdown("""
<style>
.stApp { background: #f4f7fb; }
.block-container { max-width: 1380px; padding-top: 1.5rem; padding-bottom: 3rem; }
[data-testid="stHeader"] { background: rgba(0,0,0,0); }
.hero { padding: 30px 34px; border-radius: 22px; background: linear-gradient(120deg,#173b68,#3277ad); color: white; margin-bottom: 22px; }
.hero h1 { color: white; font-size: 2.15rem; margin: 0 0 8px 0; }
.hero p { color: #e8f2fb; font-size: 1rem; margin: 0; }
.card-note { background: white; border: 1px solid #e3eaf2; border-radius: 16px; padding: 18px 20px; min-height: 108px; margin-bottom: 8px; }
.card-note h3 { color: #1d426b; margin: 0 0 8px 0; font-size: 1.08rem; }
.card-note p { color: #5d6d7e; margin: 0; font-size: .92rem; }
div[data-testid="stMetric"] { background: white; border: 1px solid #e6ebf2; padding: 15px; border-radius: 14px; }
div[data-testid="stDataFrame"] { background: white; border-radius: 12px; }
.stButton > button { border-radius: 10px; min-height: 46px; font-weight: 650; }
.stButton > button[kind="primary"] { background: #245b91; border-color: #245b91; }
section[data-testid="stSidebar"] { display: none; }
</style>
""", unsafe_allow_html=True)

# -------------------- 国家学生体质健康标准及原有计算函数（保持不变） --------------------
# -------------------- 国家学生体质健康标准（2014修订）大学组参考数据 --------------------
# 单项评分阈值来自公开的《国家学生体质健康标准（2014年修订）》大学组评分表。
# 低于最低列出的阈值时按10分计；高于最高阈值时按100分计。
SCORES = [100, 95, 90, 85, 80, 78, 76, 74, 72, 70, 68, 66, 64, 62, 60, 50, 40, 30, 20, 10]

# 阈值顺序与SCORES对应；高值较好项目用 descending=False 处理
TABLES = {
    "肺活量": {
        ("男", "低年级"): [5040, 4920, 4800, 4550, 4300, 4180, 4060, 3940, 3820, 3700, 3580, 3460, 3340, 3220, 3100, 2940, 2780, 2620, 2460, 2300],
        ("男", "高年级"): [5140, 5020, 4900, 4650, 4400, 4280, 4160, 4040, 3920, 3800, 3680, 3560, 3440, 3320, 3200, 3030, 2860, 2690, 2520, 2350],
        ("女", "低年级"): [3400, 3350, 3300, 3150, 3000, 2900, 2800, 2700, 2600, 2500, 2400, 2300, 2200, 2100, 2000, 1960, 1920, 1880, 1840, 1800],
        ("女", "高年级"): [3450, 3400, 3350, 3200, 3050, 2950, 2850, 2750, 2650, 2550, 2450, 2350, 2250, 2150, 2050, 2010, 1970, 1930, 1890, 1850],
    },
    "50米跑": {
        ("男", "低年级"): [6.7, 6.8, 6.9, 7.0, 7.1, 7.3, 7.5, 7.7, 7.9, 8.1, 8.3, 8.5, 8.7, 8.9, 9.1, 9.3, 9.5, 9.7, 9.9, 10.1],
        ("男", "高年级"): [6.6, 6.7, 6.8, 6.9, 7.0, 7.2, 7.4, 7.6, 7.8, 8.0, 8.2, 8.4, 8.6, 8.8, 9.0, 9.2, 9.4, 9.6, 9.8, 10.0],
        ("女", "低年级"): [7.5, 7.6, 7.7, 8.0, 8.3, 8.5, 8.7, 8.9, 9.1, 9.3, 9.5, 9.7, 9.9, 10.1, 10.3, 10.5, 10.7, 10.9, 11.1, 11.3],
        ("女", "高年级"): [7.4, 7.5, 7.6, 7.9, 8.2, 8.4, 8.6, 8.8, 9.0, 9.2, 9.4, 9.6, 9.8, 10.0, 10.2, 10.4, 10.6, 10.8, 11.0, 11.2],
    },
    "坐位体前屈": {
        ("男", "低年级"): [24.9, 23.1, 21.3, 19.5, 17.7, 16.3, 14.9, 13.5, 12.1, 10.7, 9.3, 7.9, 6.5, 5.1, 3.7, 2.7, 1.7, 0.7, -0.3, -1.3],
        ("男", "高年级"): [25.1, 23.3, 21.5, 19.9, 18.2, 16.8, 15.4, 14.0, 12.6, 11.2, 9.8, 8.4, 7.0, 5.6, 4.2, 3.2, 2.2, 1.2, 0.2, -0.8],
        ("女", "低年级"): [25.8, 24.0, 22.2, 20.6, 19.0, 17.7, 16.4, 15.1, 13.8, 12.5, 11.2, 9.9, 8.6, 7.3, 6.0, 5.2, 4.4, 3.6, 2.8, 2.0],
        ("女", "高年级"): [26.3, 24.4, 22.4, 21.0, 19.5, 18.2, 16.9, 15.6, 14.3, 13.0, 11.7, 10.4, 9.1, 7.8, 6.5, 5.7, 4.9, 4.1, 3.3, 2.5],
    },
    "立定跳远": {
        ("男", "低年级"): [273, 268, 263, 256, 248, 244, 240, 236, 232, 228, 224, 220, 216, 212, 208, 203, 198, 193, 188, 183],
        ("男", "高年级"): [275, 270, 265, 258, 250, 246, 242, 238, 234, 230, 226, 222, 218, 214, 210, 205, 200, 195, 190, 185],
        ("女", "低年级"): [207, 201, 195, 188, 181, 178, 175, 172, 169, 166, 163, 160, 157, 154, 151, 146, 141, 136, 131, 126],
        ("女", "高年级"): [208, 202, 196, 189, 182, 179, 176, 173, 170, 167, 164, 161, 158, 155, 152, 147, 142, 137, 132, 127],
    },
    "力量项目": {
        ("男", "低年级"): [19, 18, 17, 16, 15, None, 14, None, 13, None, 12, None, 11, None, 10, 9, 8, 7, 6, 5],
        ("男", "高年级"): [20, 19, 18, 17, 16, None, 15, None, 14, None, 13, None, 12, None, 11, 10, 9, 8, 7, 6],
        ("女", "低年级"): [56, 54, 52, 49, 46, 44, 42, 40, 38, 36, 34, 32, 30, 28, 26, 24, 22, 20, 18, 16],
        ("女", "高年级"): [57, 55, 53, 50, 47, 45, 43, 41, 39, 37, 35, 33, 31, 29, 27, 25, 23, 21, 19, 17],
    },
    "耐力跑": {
        ("男", "低年级"): [197, 202, 207, 214, 222, 227, 232, 237, 242, 247, 252, 257, 262, 267, 272, 292, 312, 332, 352, 372],
        ("男", "高年级"): [195, 200, 205, 212, 220, 225, 230, 235, 240, 245, 250, 255, 260, 265, 270, 290, 310, 330, 350, 370],
        ("女", "低年级"): [198, 204, 210, 217, 224, 229, 234, 239, 244, 249, 254, 259, 264, 269, 274, 284, 294, 304, 314, 324],
        ("女", "高年级"): [196, 202, 208, 215, 222, 227, 232, 237, 242, 247, 252, 257, 262, 267, 272, 282, 292, 302, 312, 322],
    }
}

WEIGHTS = {"BMI": 0.15, "肺活量": 0.15, "50米跑": 0.20, "坐位体前屈": 0.10,
           "立定跳远": 0.10, "力量项目": 0.10, "耐力跑": 0.20}

def score_by_table(value, thresholds, higher_better=True):
    """按评分阈值查找分数；阈值按分数从高到低排列。"""
    for score, threshold in zip(SCORES, thresholds):
        if threshold is None:
            continue
        if higher_better and value >= threshold:
            return score
        if not higher_better and value <= threshold:
            return score
    return 10

def bmi_score(bmi, sex):
    bmi = round(float(bmi), 1)  # 按标准保留1位小数，避免边界浮点误差
    if sex == "男":
        if 17.9 <= bmi <= 23.9: return 100, "正常"
        if bmi <= 17.8: return 80, "低体重"
    else:
        if 17.2 <= bmi <= 23.9: return 100, "正常"
        if bmi <= 17.1: return 80, "低体重"
    if 24 <= bmi <= 27.9: return 80, "超重"
    return 60, "肥胖"

def grade_from_total(total):
    if total >= 90: return "优秀"
    if total >= 80: return "良好"
    if total >= 60: return "及格"
    return "不及格"

def sec_to_mmss(seconds):
    return f"{int(seconds)//60}:{int(seconds)%60:02d}"

# -------------------- 页面导航：真正的卡片式首页 --------------------
PAGES = {
    "个人信息与体测": "填写个人资料、生活习惯和六项体测成绩",
    "体测诊断": "查看男女分性别评分、总分、等级和薄弱项解释",
    "KNN智能分析": "根据饮食与运动习惯进行机器学习分类",
    "运动计划": "根据薄弱项目生成每周训练安排",
    "七天饮食计划": "结合饮食偏好和BMI提示生成食物搭配",
    "每日打卡": "记录每天饮食、运动和身体感受",
    "复测对比": "保存历次成绩、查看变化趋势并下载记录",
}
if st.session_state.get("_app_build") != APP_BUILD:
    # 升级到本版时回到空白首页，避免旧版表单状态残留；历史打卡和复测记录保留。
    for k in ["sex","year_group","age","height","weight","diet_pattern","breakfast","protein","vegetables","diet_style","budget","exercise_days","exercise_minutes","training_experience","available_days","lung","run50","sit_reach","jump","strength_male","strength_female","endurance_male","endurance_female","strength","endurance"]:
        st.session_state.pop(k, None)
    st.session_state.page = "首页"
    st.session_state.analysis_started = False
    st.session_state["_app_build"] = APP_BUILD
elif "page" not in st.session_state:
    st.session_state.page = "首页"
if "analysis_started" not in st.session_state:
    st.session_state.analysis_started = False
if "daily_logs" not in st.session_state:
    st.session_state.daily_logs = load_records(DAILY_LOG_FILE)
if "test_history" not in st.session_state:
    st.session_state.test_history = load_records(TEST_HISTORY_FILE)

if st.session_state.pop("_reset_inputs_next_run", False):
    for k in PROFILE_WIDGET_KEYS + ["strength", "endurance"]:
        st.session_state.pop(k, None)
    st.session_state.analysis_started = False
    try:
        if os.path.exists(PROFILE_FILE):
            os.remove(PROFILE_FILE)
    except OSError:
        pass

# 每次运行页面脚本时，都从统一档案恢复缺失字段。
# Streamlit切换页面后可能清理未渲染的输入控件状态，因此不能只在首次启动时读取。
# 这里仅补回当前session_state中不存在的字段，不覆盖用户正在编辑的新值。
saved_profile = load_saved_profile()
if saved_profile:
    for key in PROFILE_WIDGET_KEYS + ["strength", "endurance"]:
        if key in saved_profile and key not in st.session_state:
            st.session_state[key] = saved_profile[key]
    # 有已保存档案时允许各功能模块读取并使用；完整性仍由下面的required_fields统一校验。
    st.session_state.analysis_started = True

today = str(date.today())
page = st.session_state.page
if page != "首页":
    top_left, top_right = st.columns([5, 1])
    with top_left:
        st.caption("大学生健康管理与体测提升系统  /  " + page)
    with top_right:
        if st.button("← 返回首页", use_container_width=True):
            # 从资料录入页离开前先保存当前草稿，即使尚未填写完整也不丢失。
            if page == "个人信息与体测":
                try:
                    autosave_profile_draft()
                except OSError as e:
                    st.error(f"自动保存失败：{e}。请检查项目文件夹写入权限。")
                    st.stop()
            st.session_state.page = "首页"
            st.rerun()

if page == "首页":
    st.markdown("""<div class="hero"><h1>🏃 大学生健康管理与体测提升系统</h1><p>体测诊断 · 男女分性别评分 · 智能分析 · 个性化运动 · 七天饮食 · 每日追踪</p></div>""", unsafe_allow_html=True)
    if os.path.exists(PROFILE_FILE):
        st.success("已读取本机保存的个人档案。无需重复填写；如需更新资料或录入新一轮成绩，可进入“个人信息与体测”修改并保存。")
    else:
        st.info("首次使用请从“个人信息与体测”开始。系统不会预填个人资料或体测成绩；填写并点击开始分析后，才会保存档案。")
    st.subheader("功能工作台")
    card_rows = [
        [("📝 个人信息与体测", "填写性别、年级、年龄、身高体重、饮食运动习惯及全部体测成绩。"),
         ("📊 体测诊断", "依据性别和年级对应的评分表，查看六项体测与BMI评分。"),
         ("🤖 KNN智能分析", "分析饮食和运动习惯类别；模型仅用于课程演示。")],
        [("🏃 运动计划", "结合低分项目、性别对应的力量项目和耐力跑制定训练建议。"),
         ("🥗 七天饮食计划", "根据饮食偏好、BMI提示和训练需要查看七天搭配模板。"),
         ("✅ 每日打卡", "记录早餐、蛋白质、蔬果、补水、训练和疲劳感。")],
        [("📈 复测对比", "保存复测结果、比较首次与最近一次成绩并下载CSV。"),
         ("📚 使用说明", "了解评分口径、数据限制和使用流程。"),
         ("🛡️ 健康提示", "查看训练安全与个体差异说明。")],
    ]
    for row in card_rows:
        cols = st.columns(3, gap="large")
        for col, (title, desc) in zip(cols, row):
            with col:
                st.markdown(f'<div class="card-note"><h3>{title}</h3><p>{desc}</p></div>', unsafe_allow_html=True)
                target = title.split(" ", 1)[1]
                if target in PAGES:
                    if st.button("进入功能  →", key="go_" + target, use_container_width=True):
                        st.session_state.page = target
                        st.rerun()
                elif target == "使用说明":
                    if st.button("查看说明  →", key="go_help", use_container_width=True):
                        st.session_state.page = "使用说明"
                        st.rerun()
                else:
                    if st.button("查看提示  →", key="go_safety", use_container_width=True):
                        st.session_state.page = "健康提示"
                        st.rerun()
    st.markdown("### 推荐使用流程")
    st.markdown("**填写个人资料与体测 → 查看体测诊断 / KNN → 查看运动与饮食计划 → 每日打卡 → 定期复测**")
    st.caption("评分阈值为课程项目参考实现；正式成绩以学校当前执行的官方体测标准为准。")
    st.caption(f"当前程序版本：{APP_BUILD}")


# -------------------- 个人信息与体测录入（首次全部留空） --------------------
if page == "个人信息与体测":
    # Streamlit会在某个页面不再渲染控件时清理其widget状态；重新进入录入页时从草稿恢复。
    saved_profile_for_form = load_saved_profile()
    for key, value in saved_profile_for_form.items():
        if key in PROFILE_WIDGET_KEYS + ["strength", "endurance"] and key not in st.session_state:
            st.session_state[key] = value
    st.title("📝 个人信息与体测录入")
    st.caption("录入过程中系统会自动保存草稿；返回首页或进入其他功能模块时，系统会从同一份档案恢复资料。填写完整后点击“保存资料并开始智能分析”。")
    st.subheader("一、个人基本信息")
    a,b,c = st.columns(3)
    with a:
        sex = st.selectbox("性别", ["男", "女"], index=None, placeholder="请选择性别", key="sex")
    with b:
        year_group = st.selectbox("大学年级", ["大一", "大二", "大三", "大四"], index=None, placeholder="请选择年级", key="year_group")
    with c:
        age = st.number_input("年龄（岁）", min_value=16, max_value=60, value=None, placeholder="请输入年龄", key="age")
    a,b = st.columns(2)
    with a:
        height = st.number_input("身高（cm）", min_value=120.0, max_value=230.0, value=None, step=0.5, placeholder="请输入身高", key="height")
    with b:
        weight = st.number_input("体重（kg）", min_value=30.0, max_value=200.0, value=None, step=0.5, placeholder="请输入体重", key="weight")

    st.subheader("二、饮食与生活习惯")
    a,b,c = st.columns(3)
    with a:
        diet_pattern = st.selectbox("饮食规律程度", ["比较规律", "一般", "经常漏餐"], index=None, placeholder="请选择", key="diet_pattern")
        breakfast = st.selectbox("早餐习惯", ["每天吃", "偶尔吃", "基本不吃"], index=None, placeholder="请选择", key="breakfast")
    with b:
        protein = st.selectbox("蛋白质食物摄入", ["每餐都有或大多数餐有", "每天1次左右", "很少"], index=None, placeholder="请选择", key="protein")
        vegetables = st.selectbox("蔬菜水果摄入", ["充足", "一般", "偏少"], index=None, placeholder="请选择", key="vegetables")
    with c:
        diet_style = st.selectbox("饮食偏好", ["无特殊限制", "不吃猪肉", "素食（蛋奶可食）", "乳糖不耐受/少奶"], index=None, placeholder="请选择", key="diet_style")
        budget = st.selectbox("每日饮食预算", ["经济型", "普通", "较宽裕"], index=None, placeholder="请选择", key="budget")

    st.subheader("三、运动基础")
    a,b,c = st.columns(3)
    with a:
        exercise_days = st.selectbox("目前每周运动天数", list(range(8)), index=None, placeholder="请选择天数", key="exercise_days")
        exercise_minutes = st.number_input("每次运动分钟数", min_value=0, max_value=180, value=None, step=5, placeholder="请输入分钟数", key="exercise_minutes")
    with b:
        training_experience = st.selectbox("运动经验", ["初学/很少运动", "有一定基础", "经常系统训练"], index=None, placeholder="请选择", key="training_experience")
        available_days = st.selectbox("每周可安排训练天数", list(range(2, 7)), index=None, placeholder="请选择天数", key="available_days")
    with c:
        st.info("训练建议会参考每周可训练天数、运动经验和体测薄弱项目。")

    st.divider()
    st.subheader("四、体测成绩")
    st.caption("耐力跑请填写总秒数，例如4分30秒填写270。")
    a,b,c = st.columns(3)
    with a:
        lung = st.number_input("肺活量（ml）", min_value=500, max_value=10000, value=None, step=50, placeholder="请输入肺活量", key="lung")
        run50 = st.number_input("50米跑（秒）", min_value=5.0, max_value=20.0, value=None, step=0.1, placeholder="请输入秒数", key="run50")
    with b:
        sit_reach = st.number_input("坐位体前屈（cm）", min_value=-20.0, max_value=50.0, value=None, step=0.5, placeholder="请输入成绩", key="sit_reach")
        jump = st.number_input("立定跳远（cm）", min_value=50, max_value=350, value=None, step=1, placeholder="请输入厘米数", key="jump")
    with c:
        if sex == "男":
            strength = st.number_input("引体向上（次）", min_value=0, max_value=100, value=None, step=1, placeholder="请输入次数", key="strength_male")
            endurance = st.number_input("1000米跑总时间（秒）", min_value=100, max_value=900, value=None, step=1, placeholder="请输入总秒数", key="endurance_male")
        elif sex == "女":
            strength = st.number_input("1分钟仰卧起坐（次）", min_value=0, max_value=100, value=None, step=1, placeholder="请输入次数", key="strength_female")
            endurance = st.number_input("800米跑总时间（秒）", min_value=100, max_value=900, value=None, step=1, placeholder="请输入总秒数", key="endurance_female")
        else:
            strength = None
            endurance = None
            st.info("请先选择性别，系统再显示对应的力量与耐力测试项目。")
        if height is not None and weight is not None:
            st.metric("BMI（自动计算）", f"{weight / ((height/100)**2):.2f}")
        else:
            st.metric("BMI（自动计算）", "待填写")

    # Streamlit会自动将带key的控件值保存在session_state中，无需重复赋值。
    if sex == "男":
        st.session_state["strength"] = strength
        st.session_state["endurance"] = endurance
    elif sex == "女":
        st.session_state["strength"] = strength
        st.session_state["endurance"] = endurance
    else:
        st.session_state["strength"] = None
        st.session_state["endurance"] = None

    # 自动保存当前草稿：用户每次修改输入、切换页面前，都会将已填内容写入本地JSON。
    try:
        autosave_profile_draft()
    except OSError as e:
        st.warning(f"自动保存草稿失败：{e}。请检查项目文件夹写入权限。")

    required_keys = [
        "sex", "year_group", "age", "height", "weight", "diet_pattern", "breakfast",
        "protein", "vegetables", "diet_style", "budget", "exercise_days", "exercise_minutes",
        "training_experience", "available_days", "lung", "run50", "sit_reach", "jump",
        "strength", "endurance"
    ]

    def collect_profile_values():
        values = {k: st.session_state.get(k) for k in PROFILE_WIDGET_KEYS}
        values["strength"] = st.session_state.get("strength")
        values["endurance"] = st.session_state.get("endurance")
        missing = [k for k in required_keys if values.get(k) is None]
        return values, missing

    st.divider()
    st.subheader("五、保存资料")
    st.info("填写完成后点击“保存个人资料”。保存后，其他功能模块会自动读取同一份档案，不需要重复填写。")
    save_col, analyze_col, clear_col = st.columns([1.2, 1.5, 1])
    with save_col:
        if st.button("💾 保存个人资料", use_container_width=True):
            values, missing = collect_profile_values()
            if missing:
                st.warning("还有必填项目未完成，请补充后再保存。")
            else:
                try:
                    save_profile({**{k: values.get(k) for k in PROFILE_WIDGET_KEYS}, "strength": values.get("strength"), "endurance": values.get("endurance")})
                    st.success("个人资料已保存。体测诊断、KNN、运动计划和饮食计划将读取这份档案。")
                except OSError as e:
                    st.error(f"资料保存失败：{e}。请检查项目文件夹是否有写入权限。")
    with analyze_col:
        if st.button("保存资料并开始智能分析", type="primary", use_container_width=True):
            values, missing = collect_profile_values()
            if missing:
                st.warning("还有必填项目未完成，请补充后再保存。")
            else:
                try:
                    save_profile({**{k: values.get(k) for k in PROFILE_WIDGET_KEYS}, "strength": values.get("strength"), "endurance": values.get("endurance")})
                    st.session_state.analysis_started = True
                    st.session_state.page = "体测诊断"
                    st.rerun()
                except OSError as e:
                    st.error(f"档案保存失败：{e}。请检查项目文件夹是否有写入权限。")
    with clear_col:
        if st.button("清空并重新填写", use_container_width=True):
            st.session_state["_reset_inputs_next_run"] = True
            st.session_state.analysis_started = False
            st.rerun()


# -------------------- 从会话读取录入值；未填写时保持None，不显示虚构结果 --------------------
sex = st.session_state.get("sex")
year_group = st.session_state.get("year_group")
level = ("低年级" if year_group in ["大一", "大二"] else "高年级") if year_group else None
age = st.session_state.get("age")
height = st.session_state.get("height")
weight = st.session_state.get("weight")
diet_pattern = st.session_state.get("diet_pattern")
breakfast = st.session_state.get("breakfast")
protein = st.session_state.get("protein")
vegetables = st.session_state.get("vegetables")
diet_style = st.session_state.get("diet_style")
budget = st.session_state.get("budget")
exercise_days = st.session_state.get("exercise_days")
exercise_minutes = st.session_state.get("exercise_minutes")
training_experience = st.session_state.get("training_experience")
available_days = st.session_state.get("available_days")
lung = st.session_state.get("lung")
run50 = st.session_state.get("run50")
sit_reach = st.session_state.get("sit_reach")
jump = st.session_state.get("jump")
strength = st.session_state.get("strength")
endurance = st.session_state.get("endurance")

required_fields = {
    "性别": sex, "大学年级": year_group, "年龄": age, "身高": height, "体重": weight,
    "饮食规律程度": diet_pattern, "早餐习惯": breakfast, "蛋白质摄入": protein,
    "蔬菜水果摄入": vegetables, "饮食偏好": diet_style, "每日饮食预算": budget,
    "每周运动天数": exercise_days, "每次运动分钟数": exercise_minutes,
    "运动经验": training_experience, "每周可训练天数": available_days,
    "肺活量": lung, "50米跑": run50, "坐位体前屈": sit_reach,
    "立定跳远": jump, "力量项目": strength, "耐力跑": endurance
}
missing_fields = [name for name, value in required_fields.items() if value is None]
analysis_ready = st.session_state.get("analysis_started", False) and not missing_fields

if st.session_state.get("analysis_started", False) and missing_fields and page != "个人信息与体测":
    st.warning("资料尚未填写完整，请先返回“个人信息与体测”补充：" + "、".join(missing_fields))
    if st.button("返回填写资料", type="primary"):
        st.session_state.page = "个人信息与体测"
        st.rerun()

if analysis_ready:
    bmi = weight / ((height / 100) ** 2)
    bmi_points, bmi_status = bmi_score(bmi, sex)
    key = (sex, level)
    item_scores = {
        "BMI": bmi_points,
        "肺活量": score_by_table(lung, TABLES["肺活量"][key], True),
        "50米跑": score_by_table(run50, TABLES["50米跑"][key], False),
        "坐位体前屈": score_by_table(sit_reach, TABLES["坐位体前屈"][key], True),
        "立定跳远": score_by_table(jump, TABLES["立定跳远"][key], True),
        "力量项目": score_by_table(strength, TABLES["力量项目"][key], True),
        "耐力跑": score_by_table(endurance, TABLES["耐力跑"][key], False),
    }
    total = sum(item_scores[k] * WEIGHTS[k] for k in WEIGHTS)
    total_grade = grade_from_total(total)
    display_names = {
        "BMI": "BMI", "肺活量": "肺活量", "50米跑": "50米跑", "坐位体前屈": "坐位体前屈",
        "立定跳远": "立定跳远", "力量项目": "引体向上" if sex == "男" else "1分钟仰卧起坐",
        "耐力跑": "1000米跑" if sex == "男" else "800米跑",
    }
    result_df = pd.DataFrame([
        {"项目": display_names[k], "单项分": item_scores[k], "权重": f"{int(WEIGHTS[k]*100)}%", "加权得分": round(item_scores[k]*WEIGHTS[k], 2)}
        for k in WEIGHTS
    ])
    ranked = sorted(item_scores.items(), key=lambda x: x[1])
    weak_items = [k for k, v in ranked if k != "BMI" and v <= 80][:3]
    if not weak_items:
        weak_items = [k for k, v in ranked if k != "BMI"][-2:]


# -------------------- 体测诊断模块 --------------------
if page == "体测诊断":
    st.title("📊 体测评分与薄弱项诊断")
    if not analysis_ready:
        st.info("请先完成个人资料与全部体测成绩录入，再点击“开始智能分析”。")
        if st.button("前往填写", type="primary"):
            st.session_state.page = "个人信息与体测"; st.rerun()
    else:
        st.markdown(f"**分析对象：{sex}生｜{year_group}｜{age}岁**")
        st.caption("系统根据性别与年级选择对应评分阈值；男生力量项目为引体向上、耐力项目为1000米跑，女生力量项目为1分钟仰卧起坐、耐力项目为800米跑。")
        st.divider()
        st.header("⑤ 体测评分与薄弱项诊断")
        m1, m2, m3 = st.columns(3)
        m1.metric("体测总分（参考）", f"{total:.1f}")
        m2.metric("综合等级（参考）", total_grade)
        m3.metric("BMI分类", bmi_status)
        st.dataframe(result_df, use_container_width=True, hide_index=True)
        st.caption("注：此处按2014年修订版大学组基础评分权重计算参考总分，未纳入附加分和学校可能采用的最新执行细则；正式成绩以学校体测系统为准。")
        st.subheader("薄弱项目解释")
        explanations = {
            "肺活量": "主要关注呼吸功能相关体能表现。可逐步建立规律有氧活动，避免把憋气或强行深呼吸当作训练。",
            "50米跑": "主要涉及起跑反应、加速能力、跑姿和下肢快速力量。训练应重视充分热身和短距离高质量练习。",
            "坐位体前屈": "反映躯干前屈相关柔韧性。建议温和、规律地练习腘绳肌和髋部活动度，不要弹震式压腿。",
            "立定跳远": "涉及下肢力量、髋膝踝协调和摆臂起跳技术。先练基础力量与落地缓冲，再逐步增加跳跃练习。",
            "力量项目": "男生侧重上肢拉力和肩胛控制；女生侧重躯干稳定与腹部耐力。训练量应按当前能力递进。",
            "耐力跑": "主要关注有氧耐力和配速。以能完整说短句的轻松跑为基础，再逐步加入短间歇，不建议一开始频繁冲刺。"
        }
        for item in weak_items:
            st.warning(f"**{display_names[item]}：{item_scores[item]}分。** {explanations[item]}")

        if bmi_status == "低体重":
            st.warning("BMI处于低体重分类。饮食计划将优先保障足够能量和营养，不安排减脂或刻意限制主食；若近期体重持续下降、月经异常、疲劳或食欲明显变化，建议咨询校医院/医生或注册营养师。")
        elif bmi_status in ["超重", "肥胖"]:
            st.info("BMI分类提示需要关注体重管理，但不建议极端节食。应以规律饮食、适量运动和专业评估为基础。")
        st.subheader("性别对应项目与评分口径")
        if sex == "男":
            st.write("本次按男生大学组标准评分：力量项目采用引体向上，耐力项目采用1000米跑；肺活量、50米跑、坐位体前屈和立定跳远均使用男生对应年级阈值。BMI参考区间按男生口径判定。")
            st.info("男生力量与耐力重点：结合引体向上表现关注上肢拉力、肩胛控制和核心稳定；结合1000米跑表现关注有氧耐力、配速和跑步经济性。")
        else:
            st.write("本次按女生大学组标准评分：力量项目采用1分钟仰卧起坐，耐力项目采用800米跑；肺活量、50米跑、坐位体前屈和立定跳远均使用女生对应年级阈值。BMI参考区间按女生口径判定。")
            st.info("女生力量与耐力重点：结合1分钟仰卧起坐表现关注躯干稳定和腹部耐力；结合800米跑表现关注有氧耐力、配速和跑步经济性。")
        st.caption("说明：男女使用各自对应的大学组评分阈值，不将不同性别的原始次数、距离或跑步时间直接横向比较。")

# -------------------- KNN模块 --------------------
if page == "KNN智能分析":
    st.title("🤖 KNN生活方式分类")
    if not analysis_ready:
        st.info("请先填写完整个人资料并开始分析。")
        if st.button("前往填写", type="primary"):
            st.session_state.page = "个人信息与体测"; st.rerun()
    else:
        st.caption(f"当前分析对象：{sex}生｜{year_group}。KNN分类输入为饮食与运动习惯特征；当前模型本身不使用性别特征。")
        st.header("⑥ KNN生活方式分类（课程机器学习模块）")
        # 使用当前脚本所在目录定位模型，不受从哪个终端目录启动的影响。
        knn_path = os.path.join(BASE_DIR, "model", "knn_model.pkl")
        knn_result = "未检测到已保存的KNN模型"
        if os.path.exists(knn_path):
            try:
                knn_model = joblib.load(knn_path)
                breakfast_map = {"基本不吃": 0, "偶尔吃": 1, "每天吃": 2}
                veg_map = {"偏少": 0, "一般": 1, "充足": 2}
                diet_map = {"经常漏餐": 0, "一般": 1, "比较规律": 2}
                protein_map = {"很少": 0, "每天1次左右": 1, "每餐都有或大多数餐有": 2}
                x_user = pd.DataFrame([{
                    "breakfast": breakfast_map.get(breakfast, 1),
                    "vegetables": veg_map.get(vegetables, 1),
                    "diet_regular": diet_map.get(diet_pattern, 1),
                    "exercise_days": exercise_days,
                    "exercise_minutes": exercise_minutes
                }])
                pred = int(knn_model.predict(x_user)[0])
                names = {
                    0: "饮食和运动习惯都比较规律",
                    1: "饮食较规律，但运动不足",
                    2: "运动较规律，但饮食有待改善",
                    3: "饮食和运动习惯都有改善空间"
                }
                knn_result = names.get(pred, "模型返回未知类别")
                st.success(f"KNN分类结果：{knn_result}")
                st.caption("该KNN模型由此前生成的模拟数据训练，分类结果仅用于课程演示，不能作为医学判断或真实体测预测。")
            except Exception as e:
                st.error(f"KNN模型读取或预测失败：{e}")
        else:
            st.info(f"未找到模型文件：{knn_path}。体测评分、饮食计划和运动计划仍可正常使用；请确认项目目录下存在 model\\knn_model.pkl。")


# -------------------- 运动计划模块 --------------------
if page == "运动计划":
    st.title("🏃 个性化每周运动计划")
    if not analysis_ready:
        st.info("请先完成体测分析，系统才能依据薄弱项目生成运动计划。")
        if st.button("前往填写", type="primary"):
            st.session_state.page = "个人信息与体测"; st.rerun()
    else:
        st.caption(f"计划依据：{sex}生｜{year_group}｜运动经验：{training_experience}｜每周可训练{available_days}天。")
        st.divider()
        st.header("⑦ 根据薄弱项目生成每周运动计划")

        training_bank = {
            "50米跑": [
                ("周一", "速度技术", "热身10分钟；20米加速跑4组，每组间休息2分钟；跑姿练习4组；放松5分钟。"),
                ("周四", "短距离速度", "热身10分钟；30米渐进加速跑4组，强度约七成到八成；每组充分休息2分钟；不要冲刺到动作变形。")
            ],
            "立定跳远": [
                ("周二", "下肢基础力量", "椅子深蹲2组×10次、臀桥2组×12次、提踵2组×15次；动作稳定后再增加难度。"),
                ("周六", "跳跃技术", "原地摆臂与屈膝练习；小幅连续跳2组×5次；立定跳远技术练习3组×3次；每次注意屈膝缓冲落地。")
            ],
            "肺活量": [
                ("周三", "轻松有氧", "快走或轻松慢跑20—30分钟，保持可以说短句的强度；结束后慢走5分钟。"),
                ("周六", "有氧耐力", "快走、骑行或游泳20—30分钟；逐周增加时间，不做憋气训练。")
            ],
            "坐位体前屈": [
                ("周三", "柔韧性练习", "腘绳肌温和拉伸每侧2—3次，每次20—30秒；髋部活动练习；不弹震、不忍痛。"),
                ("周日", "活动度恢复", "轻柔腿后侧、臀部和髋部拉伸10—15分钟，配合轻松散步。")
            ],
            "力量项目": [
                ("周二", "力量基础", "男生：弹力带划船/辅助引体向上2—3组×6—10次；女生：死虫2组×10次、平板支撑2组×15—30秒、卷腹2组×8—12次。"),
                ("周五", "核心与力量", "男生：斜板俯身划船或弹力带下拉2组×10次；女生：鸟狗2组×8次/侧、臀桥2组×12次；全程保持动作标准。")
            ],
            "耐力跑": [
                ("周一", "轻松有氧跑", "快走与慢跑交替20—25分钟，保持可以说短句的强度。"),
                ("周五", "节奏与间歇入门", "热身10分钟；慢跑2分钟+快走2分钟，重复4—5轮；结束后慢走放松。")
            ]
        }
        selected_sessions = []
        for item in weak_items[:2]:
            selected_sessions.extend(training_bank.get(item, []))
        if selected_sessions:
            st.subheader("薄弱项目专项训练内容")
            st.dataframe(pd.DataFrame(selected_sessions, columns=["建议日期", "训练主题", "具体内容"]), use_container_width=True, hide_index=True)

        # 基础周安排
        week_plan = [
            ("周一", "轻松有氧/速度练习", "根据薄弱项目执行一项；如果当天疲劳，改为散步20分钟。"),
            ("周二", "力量训练", "选择适合自身水平的基础力量训练，动作规范优先。"),
            ("周三", "恢复与柔韧", "轻松步行或温和拉伸15—20分钟。"),
            ("周四", "专项训练", "围绕第一薄弱项目进行技术练习，避免连续高强度。"),
            ("周五", "有氧或核心", "轻松跑/快走20—30分钟，或进行核心稳定训练。"),
            ("周六", "第二专项训练", "围绕第二薄弱项目进行低到中等强度训练。"),
            ("周日", "休息与复盘", "休息、轻松散步，记录本周训练感受。")
        ]
        # 按可训练天数提供休息提醒
        st.write(f"系统优先安排：**{display_names.get(weak_items[0], weak_items[0]) if weak_items else '综合体能'}**，并兼顾其他薄弱项。")
        training_df = pd.DataFrame(week_plan, columns=["日期", "训练主题", "训练安排"])
        if available_days <= 3:
            training_df.loc[training_df["日期"].isin(["周三", "周五", "周六"]), "训练安排"] = "恢复日：轻松步行或柔韧练习10—20分钟，不安排高强度专项训练。"
        st.dataframe(training_df, use_container_width=True, hide_index=True)
        st.caption("每次训练前热身8—10分钟，训练后放松5—10分钟。初学者先按较低组数执行；每周至少安排1—2天恢复。若存在伤病或运动禁忌，应先咨询专业人员。")

# -------------------- 饮食计划模块 --------------------
if page == "七天饮食计划":
    st.title("🥗 个性化七天饮食计划")
    if not analysis_ready:
        st.info("请先填写个人资料和体测信息，系统才能结合BMI及饮食偏好生成计划。")
        if st.button("前往填写", type="primary"):
            st.session_state.page = "个人信息与体测"; st.rerun()
    else:
        st.caption(f"计划依据：{sex}生｜BMI分类：{bmi_status}｜饮食偏好：{diet_style}｜预算：{budget}。食谱模板不按性别简单限制食量，份量需结合个人实际调整。")
        st.divider()
        st.header("⑧ 个性化七天饮食计划")
        st.write("食谱根据你的饮食偏好和BMI提示调整。食堂可按同类食物替换；主食、蛋白质和蔬菜都不建议长期省略。")

        protein_options = {
            "无特殊限制": ["鸡蛋、牛奶、鸡肉", "鱼肉、豆腐", "瘦肉、鸡蛋", "鱼肉、酸奶", "鸡肉、豆制品", "鸡蛋、牛肉", "鱼肉、豆腐"],
            "不吃猪肉": ["鸡蛋、牛奶、鸡肉", "鱼肉、豆腐", "鸡肉、鸡蛋", "鱼肉、酸奶", "牛肉、豆制品", "鸡蛋、鸡肉", "鱼肉、豆腐"],
            "素食（蛋奶可食）": ["鸡蛋、牛奶、豆腐", "豆腐、豆浆", "鸡蛋、鹰嘴豆", "牛奶、豆制品", "鸡蛋、豆腐", "豆浆、豆腐", "鸡蛋、豆类"],
            "乳糖不耐受/少奶": ["鸡蛋、无乳糖奶/豆浆", "鱼肉、豆腐", "鸡肉、鸡蛋", "鱼肉、豆浆", "鸡肉、豆制品", "鸡蛋、豆浆", "鱼肉、豆腐"]
        }
        carbs = ["燕麦/全麦面包", "米饭/杂粮饭", "红薯/玉米", "米饭/面食", "全麦馒头/杂粮饭", "土豆/米饭", "米饭/杂粮饭"]
        vegetable_dishes = ["西兰花、胡萝卜", "青菜、番茄", "菠菜、菌菇", "西葫芦、彩椒", "生菜、黄瓜", "时令绿叶菜", "番茄、菜花"]
        fruit_list = ["香蕉/苹果", "橙子/猕猴桃", "苹果/梨", "香蕉/橘子", "当季水果", "猕猴桃/苹果", "当季水果"]

        meal_rows = []
        for i in range(7):
            p = protein_options[diet_style][i]
            if bmi_status == "低体重":
                note = "不要刻意减主食；若正餐量不足，可增加一份酸奶/豆浆、鸡蛋或主食加餐。"
            elif bmi_status in ["超重", "肥胖"]:
                note = "保持三餐规律，优先选择蒸煮炖和少油烹调，不跳餐、不极端节食。"
            else:
                note = "保持食物多样，按饥饿感和活动量调整份量。"
            meal_rows.append({
                "星期": f"周{['一','二','三','四','五','六','日'][i]}",
                "早餐": f"{carbs[i]} + {p.split('、')[0]} + 水果",
                "午餐": f"米饭/杂粮饭 + {p} + {vegetable_dishes[i]}",
                "训练前/下午加餐": "香蕉/面包 + 豆浆或酸奶（按耐受选择）",
                "晚餐": f"米饭/薯类 + {p} + {vegetable_dishes[(i+2)%7]}",
                "当天提醒": note
            })
        meal_df = pd.DataFrame(meal_rows)
        st.dataframe(meal_df, use_container_width=True, hide_index=True)
        st.caption("这是食物搭配模板，不是精确热量处方。食物份量需按身高体重、训练量、饥饿感、体重变化和个人健康状况调整。饮水按口渴、天气和出汗量补充；训练前后避免尝试自己不耐受的食物。")

# -------------------- 每日打卡模块 --------------------
if page == "每日打卡":
    st.title("✅ 每日饮食与运动打卡")
    st.divider()
    st.header("⑨ 每日执行打卡")
    today = str(date.today())
    if "daily_logs" not in st.session_state:
        st.session_state.daily_logs = []
    st.write(f"打卡日期：**{today}**")
    d1, d2 = st.columns(2)
    with d1:
        st.subheader("饮食执行")
        ate_breakfast = st.checkbox("今天吃了早餐")
        ate_protein = st.checkbox("今天有摄入蛋白质食物")
        ate_veg = st.checkbox("今天吃了蔬菜和水果")
        drank_water = st.checkbox("今天有规律补水")
    with d2:
        st.subheader("运动执行")
        did_warmup = st.checkbox("运动前完成热身")
        did_training = st.checkbox("完成计划训练/轻活动")
        did_cooldown = st.checkbox("运动后放松")
        felt_ok = st.checkbox("运动过程中无明显不适")
    feeling = st.select_slider("今天训练后的疲劳感", options=["很轻松", "轻微", "适中", "较累", "非常疲劳"], value="适中")
    note = st.text_area("今日饮食/训练记录（可选）", placeholder="例如：慢跑20分钟；午餐吃了米饭、鸡肉和青菜……")
    if st.button("保存今日打卡"):
        st.session_state.daily_logs.append({
            "日期": today, "早餐": ate_breakfast, "蛋白质": ate_protein, "蔬果": ate_veg,
            "补水": drank_water, "热身": did_warmup, "完成运动": did_training,
            "放松": did_cooldown, "无明显不适": felt_ok, "疲劳感": feeling, "备注": note
        })
        try:
            save_records(DAILY_LOG_FILE, st.session_state.daily_logs)
            st.success("今日打卡已保存到本机。关闭或重启程序后仍可查看。")
        except OSError as e:
            st.error(f"打卡保存失败：{e}")
    if st.session_state.daily_logs:
        logs_df = pd.DataFrame(st.session_state.daily_logs)
        st.dataframe(logs_df, use_container_width=True, hide_index=True)
        st.download_button("下载饮食运动打卡记录CSV", logs_df.to_csv(index=False, encoding="utf-8-sig"), file_name="饮食运动打卡记录.csv", mime="text/csv")

# -------------------- 复测对比模块 --------------------
if page == "复测对比":
    st.title("📈 复测成绩记录与对比")
    if not analysis_ready:
        st.info("请先完成一次完整体测分析，才能保存本次成绩并进行复测对比。")
        if st.button("前往填写", type="primary"):
            st.session_state.page = "个人信息与体测"; st.rerun()
    else:
        st.caption(f"本次记录对象：{sex}生｜{year_group}｜{age}岁。请保持同一性别与评分口径进行历次比较。")
        st.divider()
        st.header("⑩ 复测成绩记录与对比")
        if "test_history" not in st.session_state:
            st.session_state.test_history = []
        if st.button("保存本次体测结果"):
            st.session_state.test_history.append({
                "日期": today, "性别": sex, "年级": year_group, "年龄": age,
                "总分": round(total, 1), "等级": total_grade, "BMI": round(bmi, 2),
                "肺活量": lung, "50米跑": run50, "坐位体前屈": sit_reach,
                "立定跳远": jump, "力量项目": strength, "耐力跑秒数": endurance
            })
            try:
                save_records(TEST_HISTORY_FILE, st.session_state.test_history)
                st.success("本次体测已保存到本机。下次复测后再次保存，即可比较。")
            except OSError as e:
                st.error(f"复测记录保存失败：{e}")
        if st.session_state.test_history:
            hist = pd.DataFrame(st.session_state.test_history)
            st.dataframe(hist, use_container_width=True, hide_index=True)
            if len(hist) >= 2:
                first, latest = hist.iloc[0], hist.iloc[-1]
                if first.get("性别") == latest.get("性别") and first.get("年级") == latest.get("年级"):
                    delta = latest["总分"] - first["总分"]
                    st.metric("相对首次记录的总分变化", f"{delta:+.1f}分")
                    same_group = hist[(hist["性别"] == latest["性别"]) & (hist["年级"] == latest["年级"])]
                    st.line_chart(same_group.set_index("日期")["总分"])
                    st.caption("仅对相同性别与年级口径的记录进行趋势比较；变化不代表完全由本系统方案造成。")
                else:
                    st.warning("首次记录与最近记录的性别或年级不同，评分口径不同，因此暂不计算两者的总分差。请在相同性别、年级口径下复测比较。")
            st.download_button("下载复测历史CSV", hist.to_csv(index=False, encoding="utf-8-sig"), file_name="体测复测历史.csv", mime="text/csv")

if page == "使用说明":
    st.title("📚 系统使用说明")
    st.markdown("""
    1. 首次打开系统时，个人信息、饮食运动习惯和体测成绩均为空，不会生成预设分析结果。
    2. 进入“个人信息与体测”，依次填写性别、年级、年龄、身高体重、饮食习惯、运动基础和体测成绩。
    3. 男生录入引体向上与1000米跑；女生录入1分钟仰卧起坐与800米跑。
    4. 点击“开始智能分析”，再进入体测诊断、KNN、运动计划和饮食计划页面。
    5. 每日完成打卡；复测后保存新成绩，观察变化。
    """)
    st.caption("体测阈值参考《国家学生体质健康标准（2014年修订）》大学组公开评分表。本项目为课程演示参考实现，正式成绩以学校当前执行的官方标准为准。KNN模型使用模拟训练数据，仅用于演示机器学习流程。")

if page == "健康提示":
    st.title("🛡️ 健康与训练安全提示")
    st.warning("本系统用于课程项目演示和一般健康管理参考，不替代学校正式体测成绩、医生或注册营养师建议。")
    st.markdown("""
- 训练应循序渐进，初学者先降低组数、速度和总时长。
- 每次训练前热身8—10分钟，训练后放松5—10分钟。
- 出现胸痛、晕厥、明显呼吸困难或疼痛时立即停止并寻求专业帮助。
- BMI只是体重指数，不代表体脂率或完整健康状况。
- 食谱是食物搭配模板，不是精确热量处方；有特殊疾病、伤病或饮食限制时应寻求专业建议。
""")
