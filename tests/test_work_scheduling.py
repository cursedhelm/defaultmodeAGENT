import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'agent'))
from scheduling import WorkScheduler, background_work, scheduler_for
from turns import coordinator_for


def test_background_waits_for_entire_foreground_turn_and_queued_turns():
    async def check():
        runtime = SimpleNamespace()
        scheduler = scheduler_for(runtime)
        turns = coordinator_for(runtime)
        started, release = asyncio.Event(), asyncio.Event()
        order = []
        async def foreground(name):
            async with turns.turn(name, {}) as admitted:
                assert admitted
                order.append(name)
                if name == 'first':
                    started.set()
                    await release.wait()
        async def background():
            async with scheduler.background():
                order.append('background')
        first = asyncio.create_task(foreground('first'))
        await started.wait()
        queued = asyncio.create_task(background())
        second = asyncio.create_task(foreground('second'))
        await asyncio.sleep(0)
        assert order == ['first']
        assert scheduler.state['queued_background_jobs'] == 1
        release.set()
        await asyncio.gather(first, second, queued)
        assert order == ['first', 'second', 'background']
        assert scheduler.state['foreground_turns'] == 0
        assert scheduler.state['background_jobs'] == 0
    asyncio.run(check())


def test_running_background_finishes_then_foreground_overtakes_background_queue():
    async def check():
        scheduler = WorkScheduler()
        started, release = asyncio.Event(), asyncio.Event()
        order = []
        async def background(name):
            async with scheduler.background():
                async with scheduler.inference():
                    order.append(name)
                    if name == 'running':
                        started.set()
                        await release.wait()
        running = asyncio.create_task(background('running'))
        await started.wait()
        queued = asyncio.create_task(background('queued'))
        await asyncio.sleep(0)
        async with scheduler.foreground():
            async def reply():
                async with scheduler.inference():
                    order.append('reply')
            foreground = asyncio.create_task(reply())
            await asyncio.sleep(0)
            assert order == ['running']
            release.set()
            await foreground
            assert order == ['running', 'reply']
        await asyncio.gather(running, queued)
        assert order == ['running', 'reply', 'queued']
    asyncio.run(check())


def test_background_queue_is_fifo_cancellable_and_nested_work_does_not_deadlock():
    async def check():
        runtime = SimpleNamespace()
        scheduler = scheduler_for(runtime)
        order = []
        @background_work()
        async def reflection(runtime, name):
            async with scheduler.background():
                async with scheduler.inference():
                    order.append(name)
        async with scheduler.foreground():
            tasks = [asyncio.create_task(reflection(runtime, name)) for name in ('one', 'cancelled', 'two')]
            await asyncio.sleep(0)
            tasks[1].cancel()
            await asyncio.gather(tasks[1], return_exceptions=True)
            assert scheduler.state['queued_background_jobs'] == 2
        await asyncio.gather(tasks[0], tasks[2])
        assert order == ['one', 'two']
        assert scheduler.state['queued_inference'] == 0
    asyncio.run(check())


def test_scheduler_close_releases_waiting_jobs_and_priority_can_be_disabled():
    async def check():
        scheduler = WorkScheduler()
        async def background():
            async with scheduler.background():
                raise AssertionError('closed scheduler started background work')
        async with scheduler.foreground():
            task = asyncio.create_task(background())
            await asyncio.sleep(0)
            await scheduler.close()
            result = await asyncio.gather(task, return_exceptions=True)
            assert isinstance(result[0], asyncio.CancelledError)
        scheduler = WorkScheduler(foreground_priority=False)
        async with scheduler.foreground(), scheduler.background(), scheduler.inference():
            assert scheduler.state['inference_running']
    asyncio.run(check())


def test_reflection_backlog_does_not_use_foreground_admission_capacity():
    async def check():
        from turns import TurnCoordinator
        turns = TurnCoordinator(max_pending=1)
        reflection = turns.track_task(asyncio.create_task(asyncio.Event().wait()))
        async with turns.turn('new-message', {}) as admitted:
            assert admitted
        await turns.close()
        assert reflection.cancelled()
    asyncio.run(check())


def test_tui_runtime_facade_uses_shared_priority_queue():
    async def check():
        from adapters.tui_runtime import TUIRuntime
        from bot_config import BotConfig
        calls = []
        async def generate(**kwargs):
            calls.append(kwargs['user_content'])
            return 'done'
        runtime = SimpleNamespace(settings=BotConfig(), turn_metadata={}, _api=SimpleNamespace(call_api=generate))
        scheduler = scheduler_for(runtime)
        async def background():
            async with scheduler.background():
                return await TUIRuntime.call_api(runtime, user_content='reflection')
        async with coordinator_for(runtime).turn('message', {}) as admitted:
            assert admitted
            waiting = asyncio.create_task(background())
            await asyncio.sleep(0)
            assert calls == []
            assert await TUIRuntime.call_api(runtime, user_content='reply') == 'done'
        await waiting
        assert calls == ['reply', 'reflection']
    asyncio.run(check())


def test_cancelling_a_queued_file_reflection_releases_its_temporary_files():
    async def check():
        from agent_core import _spawn_reflection
        runtime = SimpleNamespace()
        cleaned = []
        @background_work()
        async def reflect(runtime):
            raise AssertionError('reflection should remain queued')
        async with scheduler_for(runtime).foreground():
            task = _spawn_reflection(runtime, reflect(runtime), cleanup_callback=lambda: cleaned.append(True))
            await asyncio.sleep(0)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        assert cleaned == [True]
    asyncio.run(check())


def test_explicit_foreground_turn_overrides_inherited_background_context():
    async def check():
        scheduler = WorkScheduler()
        async with scheduler.background():
            async with scheduler.foreground():
                async with scheduler.inference():
                    assert scheduler.state['inference_running']
    asyncio.run(asyncio.wait_for(check(), 1))


def test_inference_logs_distinguish_queued_running_and_cancelled_with_correlation():
    from scheduling import observed_inference

    async def check():
        events = []
        waiting, running = asyncio.Event(), asyncio.Event()

        def log(event):
            events.append(event)
            if event['event'] == 'inference_waiting':
                waiting.set()
            if event['event'] == 'inference_running':
                running.set()

        runtime = SimpleNamespace(logger=SimpleNamespace(log=log), settings=SimpleNamespace(
            interactions=SimpleNamespace(pause_background_during_foreground=True, inference_log_interval_seconds=.01)))
        scheduler = scheduler_for(runtime)
        release = asyncio.Event()
        request = []

        async def call():
            async with observed_inference(runtime, {'user_content': 'private input', 'log_context': {'flow': 'dmn'}}) as kwargs:
                request.append(kwargs)
                await release.wait()

        async with scheduler.inference():
            task = asyncio.create_task(call())
            await asyncio.wait_for(waiting.wait(), 1)
            assert not request
            assert not any(e['event'] == 'inference_started' for e in events)
        await asyncio.wait_for(running.wait(), 1)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        assert events[-1]['status'] == 'cancelled'
        assert len({e['request_id'] for e in events}) == 1
        assert request[0]['log_context']['request_id'] == events[0]['request_id']
        assert all(e['flow'] == 'dmn' and 'user_content' not in e for e in events)
        assert not scheduler.state['inference_running']

    asyncio.run(check())


def test_inference_diagnostics_cannot_break_successful_calls():
    from scheduling import observed_inference

    def broken_log(event):
        raise RuntimeError('log unavailable')

    async def check():
        runtime = SimpleNamespace(logger=SimpleNamespace(log=broken_log))
        async with observed_inference(runtime, {}) as kwargs:
            assert kwargs['log_context']['request_id']
        assert not scheduler_for(runtime).state['inference_running']

    asyncio.run(check())
