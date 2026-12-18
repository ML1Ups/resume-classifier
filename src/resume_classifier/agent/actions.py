from typing import Protocol
from uuid import UUID, uuid4

import aio_pika
from aio_pika.abc import AbstractIncomingMessage
from aiormq.exceptions import DeliveryError
from pydantic import BaseModel


class RequeueAction(BaseModel):
    id: UUID
    limit: int


class RequeueResult(BaseModel):
    requeued: int
    queue_full: bool


class PendingActions:
    def __init__(self) -> None:
        self._actions: dict[UUID, RequeueAction] = {}

    def propose(self, limit: int) -> RequeueAction:
        action = RequeueAction(id=uuid4(), limit=limit)
        self._actions[action.id] = action
        return action

    def take(self, action_id: UUID) -> RequeueAction | None:
        return self._actions.pop(action_id, None)


class DeadLetters(Protocol):
    async def requeue(self, limit: int) -> RequeueResult: ...


def republished(message: AbstractIncomingMessage) -> aio_pika.Message:
    return aio_pika.Message(
        body=message.body,
        headers={key: value for key, value in message.headers.items() if not key.startswith("x-")},
        content_type=message.content_type,
        correlation_id=message.correlation_id,
        message_id=message.message_id,
        delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
    )


class RabbitDeadLetters:
    def __init__(self, url: str, dead_letter_queue: str, tasks_queue: str) -> None:
        self._url = url
        self._dead_letter_queue = dead_letter_queue
        self._tasks_queue = tasks_queue

    async def requeue(self, limit: int) -> RequeueResult:
        async with await aio_pika.connect(self._url) as connection:
            channel = await connection.channel()
            dead_letters = await channel.get_queue(self._dead_letter_queue)
            for requeued in range(limit):
                message = await dead_letters.get(fail=False)
                if message is None:
                    return RequeueResult(requeued=requeued, queue_full=False)
                try:
                    await channel.default_exchange.publish(
                        republished(message), routing_key=self._tasks_queue
                    )
                except DeliveryError:
                    await message.nack(requeue=True)
                    return RequeueResult(requeued=requeued, queue_full=True)
                await message.ack()
            return RequeueResult(requeued=limit, queue_full=False)
