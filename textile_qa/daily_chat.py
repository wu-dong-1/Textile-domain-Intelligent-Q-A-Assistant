from __future__ import annotations

import re


class DailyChatModel:
    """Small offline Chinese small-talk responder for common everyday turns."""

    _rules: tuple[tuple[re.Pattern[str], str], ...] = (
        (re.compile(r"你好|您好|嗨|哈喽|hello|hi\b", re.IGNORECASE), "你好呀！想聊点什么？"),
        (re.compile(r"你今天怎么样|你好吗|最近怎么样|你在做什么"), "我一直在这儿，随时可以陪你聊聊。你今天过得怎么样？"),
        (re.compile(r"谢谢|多谢|感谢"), "不客气！还有什么想聊的，尽管告诉我。"),
        (re.compile(r"再见|拜拜|回头见"), "再见，祝你今天顺利！想继续聊的时候随时来找我。"),
        (re.compile(r"晚安"), "晚安，祝你休息好，明天顺顺利利。"),
        (re.compile(r"你是谁|你叫什么|你叫什么名字"), "我是经纬助手，可以陪你聊日常，也能根据知识库回答纺织专业问题。"),
        (re.compile(r"你能做什么|你会什么|可以聊什么"), "日常话题可以直接聊。纺织专业问题我会先查知识库，再根据资料回答。"),
        (re.compile(r"讲个笑话|来个笑话|说个笑话"), "有根纱线去参加比赛，裁判问它准备得怎么样。它说：我已经理顺头绪了！"),
        (re.compile(r"心情不好|有点难过|不开心|很沮丧|压力.{0,5}(?:大|重)|(?:太难|好难|很难)"), "听起来你最近不太轻松。愿意说说是什么让你有这种感受吗？我可以陪你一起理一理。"),
        (re.compile(r"我好累|有点累|累死了|最近.{0,5}累"), "辛苦了。可以先稍微休息一下，喝点水、活动活动，再决定接下来要做什么。"),
        (re.compile(r"天气怎么样|今天会下雨吗|明天会下雨吗"), "我这里无法查询实时天气。你可以看看天气应用，如果告诉我天气情况，我可以帮你想想出门怎么准备。"),
    )

    def reply(self, message: str) -> str | None:
        """Return a local reply for recognized small talk, or None for other topics."""
        normalized = message.strip()
        for pattern, response in self._rules:
            if pattern.search(normalized):
                return response
        return None

    @staticmethod
    def is_personal_chat(message: str) -> bool:
        """Recognize personal updates and emotional conversation, including textile study."""
        personal_signals = (
            r"(?:我|最近|这几天).{0,14}(?:压力|心情|难过|不开心|焦虑|累|疲惫|太难|好难|很难|烦)",
            r"(?:上课|课程|作业|考试|毕设|毕业设计).{0,12}(?:压力|心情|难过|焦虑|累|疲惫|太难|好难|很难|烦)",
        )
        return any(re.search(pattern, message) for pattern in personal_signals)

    @staticmethod
    def fallback() -> str:
        return "我在听。你可以多告诉我一点，我会尽量陪你聊下去。"
