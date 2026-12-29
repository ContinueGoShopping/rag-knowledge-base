from tests.live import require_live, requires_live

from app.services.retriever import retrieve_chunks


TEST_CASES = [
    # 文档中存在明确答案的问题
    {
        "question": "课程报告需要写多少页？",
        "category": "相关"
    },
    {
        "question": "是否可以直接使用Redis作为全部中间件实现？",
        "category": "相关"
    },
    {
        "question": "大作业是否必须进行故障注入测试？",
        "category": "相关"
    },
    {
        "question": "课程作业可以只做Prompt工程吗？",
        "category": "相关"
    },
    {
        "question": "为什么建议使用Mock Agent？",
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
        "question": "这次课程作业的提交截止日期是什么时候？",
        "category": "待核实"
    },
    {
        "question": "这次课程作业占期末成绩的百分之多少？",
        "category": "待核实"
    },
    {
        "question": "本次课程作业必须使用Python开发吗？",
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
