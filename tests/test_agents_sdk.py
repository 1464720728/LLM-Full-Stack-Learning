"""Optional real-framework integration checks, with no model APIs or listeners."""
from importlib.metadata import PackageNotFoundError
from pathlib import Path
import unittest
from unittest.mock import patch
from labs.agents.sdk_bridge import SDK_LOCK, sdk_issue, main, langgraph_case, mcp_case, agents_case


class SDKEnvironmentTests(unittest.TestCase):
    def test_sdk_pins_follow_the_course_lock(self):
        lock = Path(__file__).resolve().parents[1] / 'books/01-agent-engineering/sdk-requirements-lock.txt'
        pins = set(lock.read_text(encoding='utf-8').splitlines())
        self.assertEqual(set(SDK_LOCK), {'langgraph', 'agents', 'mcp'})
        for distribution, expected in SDK_LOCK.values():
            self.assertIn(f'{distribution}=={expected}', pins)

    def test_missing_distribution_reports_a_reason(self):
        with patch('labs.agents.sdk_bridge.version', side_effect=PackageNotFoundError):
            self.assertIn('not installed', sdk_issue('mcp'))

    def test_agents_uses_the_distribution_name(self):
        with patch('labs.agents.sdk_bridge.version', return_value=SDK_LOCK['agents'][1]) as lookup:
            self.assertIsNone(sdk_issue('agents'))
            lookup.assert_called_once_with('openai-agents')

    def test_old_mcp_is_reported_before_starting_any_experiment(self):
        versions = dict(SDK_LOCK.values())
        versions['mcp'] = '1.29.0'
        with patch('labs.agents.sdk_bridge.version', side_effect=versions.__getitem__), \
                patch('labs.agents.sdk_bridge.langgraph_case') as first:
            with self.assertRaisesRegex(SystemExit, r'mcp==.*found 1\.29\.0'):
                main(['all'])
            first.assert_not_called()

    def test_matching_version_does_not_hide_broken_imports(self):
        with patch('labs.agents.sdk_bridge.version', return_value=SDK_LOCK['langgraph'][1]), \
                patch('labs.agents.sdk_bridge.langgraph_case', side_effect=ImportError('broken dependency')):
            with self.assertRaisesRegex(SystemExit, 'broken dependency'):
                main(['langgraph'])


def requires_course_sdk(part):
    reason = sdk_issue(part)
    return unittest.skipIf(reason is not None, reason or '')


class OptionalSDKTests(unittest.TestCase):
    @requires_course_sdk('langgraph')
    def test_graph_interrupt_reenters_before_resuming(self):
        result = langgraph_case()
        self.assertEqual(result['node_entries'], 2)
        self.assertEqual(result['result'], 'approved')


class OptionalAsyncSDKTests(unittest.IsolatedAsyncioTestCase):
    @requires_course_sdk('mcp')
    async def test_real_mcp_strict_arguments_and_structured_result(self):
        result = await mcp_case()
        self.assertEqual(result['result'], {'result': 42})
        self.assertTrue(result['strict_bool_rejected'])

    @requires_course_sdk('agents')
    async def test_real_runner_calls_tool_and_continues(self):
        result = await agents_case()
        self.assertEqual(result['model_calls'], 2)
        self.assertEqual(result['tool_calls'], 1)
        self.assertEqual(result['final'], '42')


if __name__ == '__main__':
    unittest.main()
