from langchain_flagsmith.params import AnthropicParams, Bool, Float, Int, OpenAIParams, Params, Str


def test_openai_preset_accepts_its_keys_inside_their_ranges():
    values = {"temperature": 0.2, "max_tokens": 1024, "reasoning_effort": "low", "seed": 7}
    accepted, problems = OpenAIParams().validate(values)
    assert accepted == values
    assert problems == []


def test_value_outside_the_range_is_dropped_with_a_reason():
    accepted, problems = OpenAIParams().validate({"temperature": 5, "max_tokens": 10})
    assert accepted == {"max_tokens": 10}
    assert problems == ['"temperature" must be a number from 0 to 2']


def test_unknown_key_is_dropped():
    accepted, problems = OpenAIParams().validate({"api_key": "x"})
    assert accepted == {}
    assert problems == ['"api_key" is not allowed for this model']


def test_booleans_are_not_numbers():
    accepted, _ = OpenAIParams().validate({"max_tokens": True, "temperature": False})
    assert accepted == {}


def test_anthropic_preset_has_no_temperature_but_allows_thinking():
    accepted, problems = AnthropicParams().validate(
        {"temperature": 0.2, "thinking": {"type": "enabled", "budget_tokens": 2048}}
    )
    assert accepted == {"thinking": {"type": "enabled", "budget_tokens": 2048}}
    assert problems == ['"temperature" is not allowed for this model']


def test_nested_key_out_of_range_is_dropped_with_its_dotted_name():
    accepted, problems = AnthropicParams().validate(
        {"thinking": {"type": "enabled", "budget_tokens": 10}}
    )
    assert accepted == {"thinking": {"type": "enabled"}}
    assert problems == ['"thinking.budget_tokens" must be a whole number from 1024 to 32000']


def test_preset_can_be_widened_and_cut():
    params = OpenAIParams(extra={"logprobs": Bool()}, drop=["seed"])
    accepted, problems = params.validate({"logprobs": True, "seed": 1})
    assert accepted == {"logprobs": True}
    assert len(problems) == 1


def test_custom_schema_checks_choices_and_types():
    params = Params({"mode": Str(("a", "b")), "k": Int(1, 3), "p": Float(0, 1)})
    accepted, problems = params.validate({"mode": "c", "k": 2.5, "p": 1})
    assert accepted == {"p": 1}
    assert len(problems) == 2
