<p align="center"><img src="../assets/weixin.jpg" alt="Weixin: official Hermes Agent plugin" width="100%"></p>

# Weixin (personal WeChat) for Hermes Agent

> Part of the [Hermes Official Plugins](../README.md), Nous Research's official plugins for Hermes Agent. Formerly built into [Hermes Agent](https://github.com/NousResearch/hermes-agent) core (`plugins/platforms/weixin`); this directory carries its full history.

Gateway platform `weixin`: connects a personal WeChat account to Hermes through Tencent's iLink Bot API.
It long-polls `getupdates` for inbound messages, echoes each peer's `context_token` on replies, and moves
images, video, voice and documents through the AES-128-ECB encrypted CDN. Cron jobs and `send_message`
deliver with `deliver=weixin` (home channel `WEIXIN_HOME_CHANNEL`), with or without a running gateway.

This plugin is **installed and enabled by default on every Hermes home** (catalog `default: true`). It does
nothing until you log in: with no `WEIXIN_*` credentials the gateway never starts the adapter.

**If you already used Weixin with Hermes, you don't need to change anything:** same platform name, same
`WEIXIN_*` env vars, same `platforms.weixin` config keys, same QR-login account files under
`<HERMES_HOME>/weixin/accounts/`. `hermes update` (or the first start after updating) installs it for you.

## Install

It is already there on a current Hermes. To reinstall after removing it:

```bash
hermes plugins install weixin
```

Python dependencies: `aiohttp` and `cryptography` (resolved under Hermes's own pins). Needs Hermes Agent `0.22.3` or newer.

## Set up

```bash
hermes gateway setup   # pick Weixin / WeChat
```

The wizard opens Tencent's iLink QR login in the terminal; scan and confirm with WeChat. Hermes saves
`WEIXIN_ACCOUNT_ID`, `WEIXIN_TOKEN` and `WEIXIN_BASE_URL` to the profile's `.env`, then asks how DMs and
groups are authorized.

| Env var | Meaning |
|---|---|
| `WEIXIN_ACCOUNT_ID`, `WEIXIN_TOKEN` | iLink bot identity from the QR login (both required) |
| `WEIXIN_BASE_URL`, `WEIXIN_CDN_BASE_URL` | iLink API / media CDN base URLs |
| `WEIXIN_DM_POLICY` | `pairing` (default), `open`, `allowlist`, `disabled` |
| `WEIXIN_GROUP_POLICY` | `disabled` (default), `open`, `allowlist` |
| `WEIXIN_ALLOWED_USERS`, `WEIXIN_GROUP_ALLOWED_USERS`, `WEIXIN_ALLOW_ALL_USERS` | access lists |
| `WEIXIN_HOME_CHANNEL`, `WEIXIN_HOME_CHANNEL_NAME` | default chat for cron / notifications |
| `WEIXIN_SPLIT_MULTILINE_MESSAGES` | send each line of a reply as its own message |

The same keys work under `platforms.weixin.extra` in `config.yaml`.

QR login connects an iLink bot identity (e.g. `...@im.bot`), not a scriptable personal account. Ordinary
WeChat groups usually cannot invite it, so DMs are the reliable channel.

## Quoted replies

The adapter uses structured reply fields only for a single iLink `ref_msg` with a server-side
reference ID and usable text. It puts the body, title, or indexed excerpt (up to 200 characters)
in `MessageEvent.reply_to_text` and the ID in `reply_to_message_id`. `reply_to_is_own_message`
is true only when the quoted author explicitly matches the bot account. The new message stays
separate so the gateway can identify quoted cron reports as past deliveries.

A quote without an ID stays inline. If a message contains multiple quotes, all stay inline in
order, even when some or all have IDs. Cores missing any of the three fields also receive
inline quotes such as `[引用: 「<excerpt>」]`.

| `ref_msg` without usable text | inline fallback |
|---|---|
| quoted media without a title | `[引用媒体]` |
| an id only, indexed local attachment | `[引用媒体: 图片 photo.jpg]` |
| an id only (`message_item.msg_id` or `ref_msg.svr_id`), no match | `[引用: msg <id>]` |
| an unrecognized nonempty `message_item` without an ID or title | `[引用: 内容不可用]` |

Inline content takes precedence. For id-only replies, the adapter checks the gateway's shared
`rich_sent_store` under `weixin:<chat_id>` without requesting chat history. It indexes accepted
inbound bodies and successful outbound chunks by server ID, plus local attachment paths and MIME
types. Inbound pairing DMs require gateway authorization. Outbound DMs skip indexing when
explicitly denied. Standalone senders without an authorization callback can still index cron
reports. Missing files and older cores without the index
fall back to the ID marker when no text is available.

For successful chunked text, explicit file sends, and standalone sends,
`SendResult.message_id` is the last chunk's server ID or `None` if the server omitted a valid ID.
`continuation_message_ids` contains earlier server IDs in send order so cron can tag each chunk.
The adapter never indexes text or media by client ID.

## Tests

```bash
cd weixin && PYTHONPATH=/path/to/hermes-agent python -m pytest -q
```
