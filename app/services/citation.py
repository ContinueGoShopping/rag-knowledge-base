import re


def extract_citation_ids(answer: str) -> list[int]:
    """
    提取回答中的资料引用编号，并按出现顺序去重。
    """

    if not isinstance(answer, str):
        raise ValueError("回答必须是字符串")

    pattern = r"\[资料\s*([0-9]+)\]"

    matches = re.findall(pattern, answer)

    citation_ids = []

    for match in matches:

        citation_id = int(match)

        if citation_id not in citation_ids:
            citation_ids.append(citation_id)

    return citation_ids


def validate_citations(
    answer: str,
    retrieved_sources: list[dict]
) -> dict:
    """
    检查模型引用的资料编号是否存在。
    """

    citation_ids = extract_citation_ids(answer)

    source_map = {}

    for source in retrieved_sources:

        reference_id = source["reference_id"]

        source_map[reference_id] = source

    cited_sources = []

    invalid_citations = []

    for citation_id in citation_ids:

        if citation_id in source_map:

            cited_sources.append(
                source_map[citation_id]
            )

        else:

            invalid_citations.append(citation_id)

    return {
        "cited_sources": cited_sources,
        "invalid_citations": invalid_citations
    }