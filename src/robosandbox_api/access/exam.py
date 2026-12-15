"""Exam factories share the exact same surface and enforcement as a session link."""

from .link import AsyncSessionLink, SessionLink, link_session, link_session_async


def exam_view(*, env=None, auth=None, sensors=None) -> SessionLink:
    return link_session(env=env, auth=auth, sensors=sensors)


async def exam_view_async(*, env=None, auth=None, sensors=None) -> AsyncSessionLink:
    return await link_session_async(env=env, auth=auth, sensors=sensors)
