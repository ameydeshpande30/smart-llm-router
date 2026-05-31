"""Minimal smoke test: send one request through the running proxy."""

from openai import OpenAI


def main() -> None:
    client = OpenAI(base_url="http://localhost:4000/v1", api_key="dummy-key")
    response = client.chat.completions.create(
        model="router-model",
        messages=[{"role": "user", "content": "Say hello"}],
    )
    print(response.choices[0].message.content)


if __name__ == "__main__":
    main()
