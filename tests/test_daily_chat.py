from textile_qa.daily_chat import DailyChatModel


def test_daily_chat_handles_common_small_talk():
    model = DailyChatModel()

    assert model.reply("谢谢你") == "不客气！还有什么想聊的，尽管告诉我。"
    assert "晚安" in model.reply("晚安")
    assert "天气应用" in model.reply("明天会下雨吗？")
    assert "说说" in model.reply("我心情不好")


def test_daily_chat_leaves_unrecognized_and_professional_topics_to_other_routes():
    model = DailyChatModel()

    assert model.reply("棉纤维的吸湿性怎么样？") is None
    assert model.reply("周末我该去哪里玩？") is None
    assert model.fallback()
