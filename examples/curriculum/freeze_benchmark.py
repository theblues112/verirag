from argparse import ArgumentParser
from pathlib import Path

from examples.curriculum.storage import PROCESSED, ROOT, dump, read, rows, sha256, write_rows

BENCHMARK = ROOT / "data/benchmarks"
# Gold labels are authored against the curriculum pages, independently of retrieval.
DEV = [
    ("ml_credits", "vi", "Môn học máy có bao nhiêu tín chỉ?", "4 credits", "p008_comp3020 p033_description_comp3020"),
    ("linear_credits", "en", "How many credits is Linear Algebra?", "4 credits", "p008_math2050 p028_description_math2050"),
    ("internship_hours", "vi", "Thực tập bao nhiêu giờ?", "640 hours", "p010_comp4870"),
    ("track_fall", "mixed", "Main vs Pathway Track Year 1 Fall có bao nhiêu tín chỉ?", "16 vs 14", "p012_main_track_year_1_fall p013_pathway_track_year_1_fall"),
    ("calculus_prereq", "en", "What is the prerequisite for Calculus II?", "Calculus I", "p028_description_math1020"),
    ("hass1010", "vi", "HASS1010 là môn gì?", "Conflicting", "p008_hass1010 p022_description_hass1010"),
    ("single_major", "en", "Minimum single-major graduation credits?", "120 credits", "p004_clause_6 p006_total"),
    ("vincore", "vi", "VinCore có bao nhiêu tín chỉ?", "31 credits", "p006_vincore p007_category_vincore"),
    ("analytics", "en", "Data Analytics concentration credits?", "12 credits", "p009_category_data_analytics"),
    ("tuition", "en", "What is the tuition fee per credit?", None, ""),
    ("profile_duration", "en", "How long is the full-time program?", "4 years", "p004_clause_5"),
    ("ai_prereq", "mixed", "COMP2050 có prerequisites gì?", "Introduction to Programming; Probability and Statistics", "p033_description_comp2050"),
    ("oasis_code", "en", "Which course code is used for OASIS?", "Conflicting", "p007_vcor1012a p027_description_vcor1010a_b"),
    ("capstone_credits", "vi", "Đồ án tốt nghiệp có bao nhiêu tín chỉ?", "6 credits", "p006_graduation_thesis_capstone p010_comp4890"),
    ("college_core", "en", "What is the College Core credit requirement?", "28 credits", "p006_college_core_requirement p008_category_college_core_requirement"),
    ("spring_track", "mixed", "Pathway Track Year 1 Spring bao nhiêu tín chỉ?", "18 credits", "p013_pathway_track_year_1_spring"),
    ("ml_pytorch", "en", "Does Machine Learning use PyTorch for assignments?", None, ""),
    ("software_code", "en", "What is the course code for Software Construction?", "Conflicting", "p008_comp2030 p032_description_comp2020_2"),
    ("academic_year", "en", "Which academic year is the framework for?", "2024–2025", "@1:Academic Year 2024"),
    ("discipline", "vi", "Yêu cầu Major Discipline có bao nhiêu tín chỉ?", "32 credits", "p006_major_discipline_requirement p008_category_major_discipline_requirement"),
]
TEST = [
    ("hass1020", "en", "What is HASS1020 called?", "Conflicting", "p008_hass1020 p023_description_hass1020"),
    ("database_credits", "vi", "COMP3030 có bao nhiêu tín chỉ?", "Conflicting", "p009_comp3030 p033_description_comp3030"),
    ("community_service", "en", "How many hours are required for Community Service Learning?", "45 hours", "p006_community_service_learning p007_cosl1010"),
    ("physical_education", "mixed", "Healthy Lifestyle cần bao nhiêu giờ?", "45 hours", "p007_vcor1021 p022_description_vcor1021_22"),
    ("program_code", "vi", "Mã chương trình Cử nhân Khoa học Máy tính là gì?", "7480101", "@1:7480101"),
    ("profile_degree", "en", "What degree is awarded?", "Bachelor of Science in Computer Science", "p004_clause_4"),
    ("minor_graduation", "mixed", "Graduation with a minor cần bao nhiêu tín chỉ?", "135 credits", "p004_clause_7 p006_total"),
    ("python_requirement", "en", "Which exact Python version is required for COMP1010?", None, ""),
    ("visa_fee", "vi", "Phí visa sinh viên là bao nhiêu?", None, ""),
    ("entr_credits", "en", "How many total credits does ENTR1022 carry?", "2 credits", "p007_entr1022 p014_description_entr1022"),
    ("lead_credits", "vi", "LEAD1031 bao nhiêu tín chỉ?", "2 credits", "p007_lead1031"),
    ("law_credits", "mixed", "LAW1010 Introduction to Law có bao nhiêu credits?", "2 credits", "p007_law1010"),
    ("psych_credits", "vi", "PSYC1010 có bao nhiêu tín chỉ?", "2 credits", "p010_psyc1010"),
    ("algorithm_credits", "en", "How many theory credits does COMP3010 have?", "3 theory credits", "p008_comp3010"),
    ("operating_prereq", "mixed", "Môn tiên quyết for Operating Systems?", "Computer Organization", "p032_description_comp2040"),
    ("computer_vision_credits", "en", "How many credits are assigned to Computer Vision?", "3 credits", "p009_comp3040 p033_description_comp3040"),
    ("nlp_credits", "vi", "COMP4020 bao nhiêu tín chỉ?", "3 credits", "p009_comp4020"),
    ("cybersecurity", "en", "How many credits does the Cybersecurity concentration require?", "12 credits", "p009_category_cybersecurity"),
    ("ai_concentration", "mixed", "AI concentration bao nhiêu tín chỉ?", "12 credits", "p009_category_artificial_intelligence"),
    ("practice_project", "vi", "COMP3090 có bao nhiêu tín chỉ thực hành?", "1 practice credit", "p010_comp3090"),
    ("main_year2_fall", "en", "How many credits in Main Track Year 2 Fall?", "18 credits", "p012_main_track_year_2_fall"),
    ("main_year3_spring", "mixed", "Main Track Year 3 Spring có bao nhiêu credits?", "0 credits", "p012_main_track_year_3_spring"),
    ("pathway_year4_fall", "vi", "Pathway Track Year 4 Fall có bao nhiêu tín chỉ?", "15 credits", "p013_pathway_track_year_4_fall"),
    ("tech_ethics", "en", "What is course TECH1010 called?", "Technology Ethics", "p007_tech1010 p014_description_tech1010"),
    ("course_grading", "en", "What percentage of COMP3020 is the final exam worth?", None, ""),
    ("unknown_code", "mixed", "ABCD9999 có bao nhiêu credits?", None, ""),
    ("science_minimum", "en", "What is the minimum number of physical science credits?", "2 credits", "@9:required min. 2 credits"),
    ("field_trips", "vi", "Sinh viên phải tham gia ít nhất bao nhiêu chuyến đi CECS1090?", "3 trips", "p010_cecs1090"),
    ("defense_hours", "mixed", "VCOR1030 National Defense Education cần bao nhiêu giờ?", "165 hours", "p007_vcor1030"),
    ("communication", "en", "Which course is Interpersonal and Multimedia Communication?", "ENGL1040", "p007_engl1040"),
]

NUMERIC = [
    ("COMP3020", 4, "p008_comp3020"), ("MATH2050", 4, "p008_math2050"),
    ("COMP3010", 4, "p008_comp3010"), ("COMP2040", 4, "p008_comp2040"),
    ("COMP3040", 3, "p009_comp3040"), ("COMP4020", 3, "p009_comp4020"),
    ("LEAD1031", 2, "p007_lead1031"), ("ENTR1022", 2, "p007_entr1022"),
    ("LAW1010", 2, "p007_law1010"), ("PSYC1010", 2, "p010_psyc1010"),
    ("Main Track Year 2 Fall", 18, "p012_main_track_year_2_fall"),
    ("Pathway Track Year 4 Fall", 15, "p013_pathway_track_year_4_fall"),
    ("COMP4890", 6, "p010_comp4890"),
]
OTHER = [
    ("COMP4870 requires 640 credits.", "p010_comp4870", "CONTRADICTED", "numeric", "en", "dev"),
    ("Main Track Year 1 Fall: 14 credits.", "p012_main_track_year_1_fall", "CONTRADICTED", "numeric", "en", "dev"),
    ("Machine Learning uses PyTorch assignments.", "p033_description_comp3020", "INSUFFICIENT", "semantic", "en", "dev"),
    ("HASS1010 is unambiguously Philosophy.", "p008_hass1010 p022_description_hass1010", "CONFLICTING", "semantic", "en", "dev"),
    ("COMP3020 has 3 total credits.", "p008_comp3020", "CONTRADICTED", "numeric", "en", "dev"),
    ("HASS1020 is Political Economy.", "p008_hass1020 p023_description_hass1020", "CONFLICTING", "semantic", "en", "test"),
    ("COMP3030 có 3 tín chỉ.", "p009_comp3030", "CONFLICTING", "numeric", "vi", "test"),
    ("Calculus I is a prerequisite for Calculus II.", "p028_description_math1020", "SUPPORTED", "semantic", "en", "dev"),
    ("Môn tiên quyết của Calculus II là Calculus I.", "p028_description_math1020", "SUPPORTED", "semantic", "vi", "dev"),
    ("Calculus II has no prerequisite.", "p028_description_math1020", "CONTRADICTED", "semantic", "en", "dev"),
    ("COMP2040 requires Computer Organization.", "p032_description_comp2040", "SUPPORTED", "semantic", "en", "test"),
    ("Môn tiên quyết của COMP2040 là Computer Organization.", "p032_description_comp2040", "SUPPORTED", "semantic", "vi", "test"),
    ("Software Construction has code COMP2030.", "p008_comp2030", "CONFLICTING", "semantic", "en", "dev"),
    ("OASIS has code VCOR1012A/B.", "p007_vcor1012a", "CONFLICTING", "semantic", "en", "dev"),
    ("The program takes four years full time.", "p004_clause_5", "SUPPORTED", "semantic", "en", "dev"),
    ("The program takes three years full time.", "p004_clause_5", "CONTRADICTED", "semantic", "en", "dev"),
    ("Students participate in at least three company field trips for CECS1090.", "p010_cecs1090", "SUPPORTED", "semantic", "en", "test"),
    ("CECS1090 requires at least five company field trips.", "p010_cecs1090", "CONTRADICTED", "semantic", "en", "test"),
    ("COMP3020 có 4 tín chỉ.", "p008_comp2030", "INSUFFICIENT", "numeric", "vi", "dev"),
    ("MATH2050 có 4 tín chỉ.", "p010_psyc1010", "INSUFFICIENT", "numeric", "vi", "dev"),
    ("COMP1010 requires Python 3.11.", "p031_description_comp1010", "INSUFFICIENT", "semantic", "en", "test"),
    ("Main Track Year 1 Fall: 16 credits.", "p013_pathway_track_year_1_fall", "INSUFFICIENT", "numeric", "en", "dev"),
]


def main():
    parser = ArgumentParser()
    parser.add_argument("--processed", type=Path, default=PROCESSED)
    parser.add_argument("--output", type=Path, default=BENCHMARK)
    args = parser.parse_args()
    chunks = {item["chunk_id"]: item for item in rows(args.processed / "chunks.jsonl")}

    def resolve(selectors):
        ids = []
        for selector in selectors.split(" " if not selectors.startswith("@") else "\x00"):
            if not selector:
                continue
            if selector.startswith("@"):
                page, phrase = selector[1:].split(":", 1)
                matches = [cid for cid, chunk in chunks.items() if chunk["page_start"] == int(page)
                           and phrase.casefold() in " ".join(chunk["text"].casefold().split())]
                if not matches:
                    raise ValueError(f"Missing benchmark gold selector: {selector}")
                ids.extend(matches)
            elif selector in chunks:
                ids.append(selector)
            else:
                raise ValueError(f"Missing benchmark gold id: {selector}")
        return list(dict.fromkeys(ids))

    questions = []
    for split, records in (("dev", DEV), ("test", TEST)):
        for group, language, question, answer, selectors in records:
            gold = resolve(selectors)
            questions.append({"id": f"qa_{group}", "group": group, "split": split,
                              "language": language, "question": question, "answerable": answer is not None,
                              "type": "unanswerable" if answer is None else "conflict" if answer == "Conflicting"
                              else "numeric" if any(char.isdigit() for char in answer) else "semantic",
                              "gold_answer": answer, "gold_evidence_ids": gold,
                              "gold_pages": sorted({chunks[cid]["page_start"] for cid in gold})})
    cases = list(OTHER)
    for index, (entity, value, cid) in enumerate(NUMERIC):
        split = "dev" if index < 2 else "test"
        unrelated = NUMERIC[(index + 1) % len(NUMERIC)][2]
        cases.extend([
            (f"{entity} has {value} credits.", cid, "SUPPORTED", "numeric", "en", split),
            (f"{entity} có {value} tín chỉ.", cid, "SUPPORTED", "numeric", "vi", split),
            (f"{entity} has {value + 1} total credits.", cid, "CONTRADICTED", "numeric", "en", split),
            (f"{entity} has {value} credits.", unrelated, "INSUFFICIENT", "numeric", "en", split),
        ])
    claims = [{"id": f"verify_{index:03}", "claim": claim, "evidence_ids": resolve(ids),
               "status": status, "type": kind, "language": language, "split": split}
              for index, (claim, ids, status, kind, language, split) in enumerate(cases, 1)]
    write_rows(args.output / "questions.jsonl", questions)
    write_rows(args.output / "verification.jsonl", claims)
    dump(args.output / "manifest.json", {"corpus_sha256": read(args.processed / "manifest.json")["pdf_sha256"],
         "files": {file: sha256(args.output / file) for file in ("questions.jsonl", "verification.jsonl")}})
    print(f"Frozen {len(questions)} questions and {len(claims)} labelled verification cases")


if __name__ == "__main__":
    main()
