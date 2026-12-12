import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from datetime import date

st.set_page_config(page_title="大学生体测提升智能规划系统", page_icon="🏃", layout="wide")

# -------------------- 页面基础设置 --------------------
st.title("🏃 大学生体测成绩提升与饮食运动智能规划系统")
st.caption("体测诊断｜薄弱项识别｜七天饮食计划｜个性化运动计划｜执行追踪｜复测对比")
st.info("本系统用于课程项目演示和一般健康管理参考，不替代学校正式体测成绩、医生或注册营养师建议。训练应循序渐进；出现胸痛、晕厥、明显呼吸困难或疼痛时立即停止并寻求专业帮助。")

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

# -------------------- 输入区 --------------------
st.sidebar.header("① 个人基本信息")
sex = st.sidebar.selectbox("性别", ["女", "男"], index=None, placeholder="请选择性别")
year_group = st.sidebar.selectbox("大学年级", ["大一", "大二", "大三", "大四"], index=None, placeholder="请选择年级")
level = ("低年级" if year_group in ["大一", "大二"] else "高年级") if year_group else None
age = st.sidebar.number_input("年龄", min_value=16, max_value=60, value=None, placeholder="请输入年龄")
height = st.sidebar.number_input("身高（cm）", min_value=120.0, max_value=230.0, value=None, step=0.5, placeholder="请输入身高")
weight = st.sidebar.number_input("体重（kg）", min_value=30.0, max_value=200.0, value=None, step=0.5, placeholder="请输入体重")

st.sidebar.header("② 饮食与生活习惯")
diet_pattern = st.sidebar.selectbox("饮食规律程度", ["比较规律", "一般", "经常漏餐"], index=None, placeholder="请选择")
breakfast = st.sidebar.selectbox("早餐习惯", ["每天吃", "偶尔吃", "基本不吃"], index=None, placeholder="请选择")
protein = st.sidebar.selectbox("蛋白质食物摄入", ["每餐都有或大多数餐有", "每天1次左右", "很少"], index=None, placeholder="请选择")
vegetables = st.sidebar.selectbox("蔬菜水果摄入", ["充足", "一般", "偏少"], index=None, placeholder="请选择")
diet_style = st.sidebar.selectbox("饮食偏好", ["无特殊限制", "不吃猪肉", "素食（蛋奶可食）", "乳糖不耐受/少奶"], index=None, placeholder="请选择")
budget = st.sidebar.selectbox("每日饮食预算", ["经济型", "普通", "较宽裕"], index=None, placeholder="请选择")

st.sidebar.header("③ 运动基础")
exercise_days = st.sidebar.selectbox("目前每周运动天数", list(range(8)), index=None, placeholder="请选择天数")
exercise_minutes = st.sidebar.number_input("每次运动分钟数", min_value=0, max_value=180, value=None, step=5, placeholder="请输入分钟数")
training_experience = st.sidebar.selectbox("运动经验", ["初学/很少运动", "有一定基础", "经常系统训练"], index=None, placeholder="请选择")
available_days = st.sidebar.selectbox("每周可安排训练天数", list(range(2, 7)), index=None, placeholder="请选择天数")

st.header("④ 输入本次体测成绩")
st.caption("成绩请按学校实际测试记录填写。耐力跑填写总秒数，例如 4分30秒请填写270。")
c1, c2, c3 = st.columns(3)
with c1:
    lung = st.number_input("肺活量（ml）", min_value=500, max_value=10000, value=None, step=50, placeholder="请输入肺活量")
    run50 = st.number_input("50米跑（秒）", min_value=5.0, max_value=20.0, value=None, step=0.1, placeholder="请输入秒数")
    sit_reach = st.number_input("坐位体前屈（cm）", min_value=-20.0, max_value=50.0, value=None, step=0.5, placeholder="请输入成绩")
with c2:
    jump = st.number_input("立定跳远（cm）", min_value=50, max_value=350, value=None, step=1, placeholder="请输入厘米数")
    if sex == "男":
        strength = st.number_input("引体向上（次）", min_value=0, max_value=100, value=None, step=1, placeholder="请输入次数")
        endurance_label = "1000米跑总时间（秒）"
    elif sex == "女":
        strength = st.number_input("1分钟仰卧起坐（次）", min_value=0, max_value=100, value=None, step=1, placeholder="请输入次数")
        endurance_label = "800米跑总时间（秒）"
    else:
        strength = None
        endurance_label = "请先在左侧选择性别"
with c3:
    endurance = st.number_input(endurance_label, min_value=100, max_value=900, value=None, step=1, placeholder="请输入总秒数", disabled=(sex is None))
    if height is not None and weight is not None:
        st.metric("BMI（自动计算）", f"{weight / ((height/100)**2):.2f}")
    else:
        st.metric("BMI（自动计算）", "待填写")
    st.caption("BMI仅为体重指数参考，不是体脂率。")

# -------------------- 开始分析前检查 --------------------
st.divider()
st.subheader("开始生成个性化分析")
start_col, reset_col = st.columns([3, 1])
with start_col:
    start_clicked = st.button("开始分析", type="primary", use_container_width=True)
with reset_col:
    reset_clicked = st.button("重新开始", use_container_width=True)
if reset_clicked:
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.rerun()
if start_clicked:
    st.session_state["analysis_started"] = True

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

if not st.session_state.get("analysis_started", False):
    st.info("请先填写左侧个人信息、饮食与运动习惯，以及本页全部体测成绩，再点击“开始分析”。首次打开时不会显示预设结果。")
    st.stop()

if missing_fields:
    st.error("以下项目尚未填写：" + "、".join(missing_fields) + "。请补充后再查看分析结果。")
    st.stop()

# -------------------- 体测诊断 --------------------
st.divider()
st.header("⑤ 体测评分与薄弱项诊断")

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
    "BMI": "BMI",
    "肺活量": "肺活量",
    "50米跑": "50米跑",
    "坐位体前屈": "坐位体前屈",
    "立定跳远": "立定跳远",
    "力量项目": "引体向上" if sex == "男" else "1分钟仰卧起坐",
    "耐力跑": "1000米跑" if sex == "男" else "800米跑",
}
result_df = pd.DataFrame([
    {"项目": display_names[k], "单项分": item_scores[k], "权重": f"{int(WEIGHTS[k]*100)}%", "加权得分": round(item_scores[k]*WEIGHTS[k], 2)}
    for k in WEIGHTS
])
m1, m2, m3 = st.columns(3)
m1.metric("体测总分（参考）", f"{total:.1f}")
m2.metric("综合等级（参考）", total_grade)
m3.metric("BMI分类", bmi_status)
st.dataframe(result_df, use_container_width=True, hide_index=True)
st.caption("注：此处按2014年修订版大学组基础评分权重计算参考总分，未纳入附加分和学校可能采用的最新执行细则；正式成绩以学校体测系统为准。")

# 找到低分项目；BMI低体重只作为营养关注项，不直接建议减重
ranked = sorted(item_scores.items(), key=lambda x: x[1])
weak_items = [k for k, v in ranked if k != "BMI" and v <= 80][:3]
if not weak_items:
    weak_items = [k for k, v in ranked if k != "BMI"][-2:]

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

# -------------------- KNN生活方式分类 --------------------
st.header("⑥ KNN生活方式分类（课程机器学习模块）")
knn_path = os.path.join("model", "knn_model.pkl")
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
    st.info("未找到 model/knn_model.pkl。体测评分、饮食计划和运动计划仍可正常使用；请确认 app.py 与 model 文件夹位于同一目录。")

# -------------------- 个性化运动计划 --------------------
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

# -------------------- 七天饮食计划 --------------------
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

# -------------------- 训练/饮食打卡 --------------------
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
    st.success("今日记录已保存到当前运行会话。建议下载CSV留存，关闭或重启程序后会话记录可能清空。")
if st.session_state.daily_logs:
    logs_df = pd.DataFrame(st.session_state.daily_logs)
    st.dataframe(logs_df, use_container_width=True, hide_index=True)
    st.download_button("下载饮食运动打卡记录CSV", logs_df.to_csv(index=False, encoding="utf-8-sig"), file_name="饮食运动打卡记录.csv", mime="text/csv")

# -------------------- 复测对比 --------------------
st.divider()
st.header("⑩ 复测成绩记录与对比")
if "test_history" not in st.session_state:
    st.session_state.test_history = []
if st.button("保存本次体测结果"):
    st.session_state.test_history.append({
        "日期": today, "总分": round(total, 1), "等级": total_grade, "BMI": round(bmi, 2),
        "肺活量": lung, "50米跑": run50, "坐位体前屈": sit_reach,
        "立定跳远": jump, "力量项目": strength, "耐力跑秒数": endurance
    })
    st.success("本次体测已保存。下次复测后再次保存，即可进行比较。")
if st.session_state.test_history:
    hist = pd.DataFrame(st.session_state.test_history)
    st.dataframe(hist, use_container_width=True, hide_index=True)
    if len(hist) >= 2:
        first, latest = hist.iloc[0], hist.iloc[-1]
        delta = latest["总分"] - first["总分"]
        st.metric("相对首次记录的总分变化", f"{delta:+.1f}分")
        st.line_chart(hist.set_index("日期")["总分"])
        st.caption("复测比较反映记录期间的变化，不代表变化完全由本系统方案造成。")
    st.download_button("下载复测历史CSV", hist.to_csv(index=False, encoding="utf-8-sig"), file_name="体测复测历史.csv", mime="text/csv")

st.divider()
st.subheader("系统使用说明")
st.markdown("""
1. 首次打开时，所有个人信息、生活习惯和体测成绩均为空。
2. 在左侧及本页填写完整信息和体测成绩。
3. 点击“开始分析”，系统计算各项参考分和加权总分。
4. 查看低分项目，并按薄弱项目安排训练。
4. 查看七天饮食模板，按个人口味、预算和食堂供应替换同类食物。
5. 每天完成打卡；复测后保存新成绩，观察变化。
""")
st.caption("数据说明：体测阈值参考《国家学生体质健康标准（2014年修订）》大学组公开评分表。不同学校执行口径、测试设备与评分细则可能存在差异，请以学校官方体测系统为准。KNN分类使用此前的模拟训练数据，只用于演示机器学习流程。")
