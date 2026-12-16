def test_answer_engine_imports_from_package():
    from src.answer import AnswerEngine

    assert AnswerEngine.__name__ == "AnswerEngine"
