from tests.live import require_live, requires_live

from app.services.retriever import retrieve_chunks


TEST_CASES = [
    # 文档中存在明确答案的问题
    {
        "question": "连续请三个工作日的年假，需要提前多久申请？",
        "category": "相关"
    },
    {
        "question": "年假余额可以直接兑换成调休吗？",
        "category": "相关"
    },
    {
        "question": "连续休六个工作日的年假需要部门负责人会签吗？",
        "category": "相关"
    },
    {
        "question": "休假申请提交后就算批准了吗？",
        "category": "相关"
    },
    {
        "question": "VPN 客户端报 E701 是什么原因？",
        "category": "相关"
    },

    # 与文档主题明显无关的问题
    {
        "question": "红烧肉怎么做？",
        "category": "无关"
    },
    {
        "question": "北京明天会下雨吗？",
        "category": "无关"
    },
    {
        "question": "如何学习游泳？",
        "category": "无关"
    },
    {
        "question": "苹果手机如何更换电池？",
        "category": "无关"
    },
    {
        "question": "西红柿炒鸡蛋需要哪些食材？",
        "category": "无关"
    },

    # 主题相关，但需要检查知识库中是否存在答案
    {
        "question": "每年集中申报年假计划的截止日期是哪天？",
        "category": "待核实"
    },
    {
        "question": "未休年假按工资的百分之多少折算？",
        "category": "待核实"
    },
    {
        "question": "提交年假申请必须使用公司手机端吗？",
        "category": "待核实"
    }
]


@requires_live
def test_distance_analysis():

    for case in TEST_CASES:

        question = case["question"]
        category = case["category"]

        chunks = retrieve_chunks(
            question=question,
            top_k=3
        )

        if not chunks:
            raise ValueError("知识库中没有可用记录")

        distances = []

        for chunk in chunks:

            distance = round(chunk["distance"], 4)

            distances.append(distance)

        print("=" * 60)
        print("问题类型：", category)
        print("用户问题：", question)
        print("Top-3距离：", distances)
        print("最近距离：", min(distances))

    print("=" * 60)
    print("距离分析实验运行完成！")


if __name__ == "__main__":
    require_live()
    test_distance_analysis()
