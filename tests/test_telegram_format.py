from bobby.platforms.telegram_format import markdown_to_html, split_message


def test_markdown_to_html():
    text = "## Next steps\n- **Build** the *menu*\n- Run `a<b`\n```cs\nif (a < b) {}\n```\nSee [docs](https://x.dev)"
    assert markdown_to_html(text) == (
        "<b>Next steps</b>\n• <b>Build</b> the <i>menu</i>\n• Run <code>a&lt;b</code>\n"
        "<pre>if (a &lt; b) {}</pre>\nSee <a href=\"https://x.dev\">docs</a>"
    )


def test_markdown_to_html_escapes_and_keeps_snake_case():
    assert markdown_to_html("use player_move_speed & <tags>") == "use player_move_speed &amp; &lt;tags&gt;"


def test_split_message_respects_limit_and_lines():
    chunks = split_message("aaa\nbbb\nccc\n", 8)
    assert chunks == ["aaa\nbbb\n", "ccc\n"]
    assert all(len(c) <= 8 for c in split_message("x" * 20, 8))
