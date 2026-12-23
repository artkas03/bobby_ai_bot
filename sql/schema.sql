-- Supabase schema for Bobby. Run once in the Supabase SQL editor.
-- The vector size must match EMBEDDING_DIMENSIONS in src/bobby/llm.py.

create extension if not exists vector;

-- Single-row LLM settings, changed with /set_key.
create table if not exists bot_config (
    id          int primary key default 1 check (id = 1),
    provider    text not null,
    model_name  text not null,
    api_key     text not null,
    updated_at  timestamptz not null default now()
);

create table if not exists chat_history (
    id            bigint generated always as identity primary key,
    chat_id       text not null,
    sender_name   text not null,
    message_text  text not null,
    is_private    boolean not null default false,
    created_at    timestamptz not null default now()
);
create index if not exists chat_history_created_at_idx on chat_history (created_at desc);

create table if not exists project_memory (
    id          bigint generated always as identity primary key,
    category    text not null default 'decision',
    content     text not null,
    author      text not null,
    embedding   vector(768) not null,
    created_at  timestamptz not null default now(),
    superseded_at timestamptz  -- set when a newer entry replaces this one
);

-- Filled by the GitHub webhook (src/bobby/platforms/github.py).
create table if not exists active_prs (
    id          bigint generated always as identity primary key,
    repo        text not null,
    pr_number   int not null,
    author      text not null,
    title       text not null,
    summary     text not null default '',
    status      text not null default 'open',  -- open / closed / merged
    updated_at  timestamptz not null default now(),
    unique (repo, pr_number)
);

-- File ids seen in chats, so an album caption or a reply can find files sent in other messages.
create table if not exists chat_files (
    id              bigint generated always as identity primary key,
    chat_id         text not null,
    message_id      bigint not null,
    media_group_id  text,
    file_id         text not null,
    file_name       text not null,
    mime_type       text not null,
    file_size       bigint not null default 0,
    created_at      timestamptz not null default now(),
    unique (chat_id, message_id, file_id)
);
create index if not exists chat_files_media_group_idx on chat_files (chat_id, media_group_id);

-- Discussions: an ordered list of questions the team goes through one by one. The bot sees every
-- message of the chat since the current question started.
create table if not exists discussions (
    id                   bigint generated always as identity primary key,
    chat_id              text not null,
    topic                text not null,
    questions            jsonb not null default '[]',  -- ["question", ...]
    current_index        int not null default 0,
    decisions            jsonb not null default '[]',  -- [{"question": ..., "decision": ...}]
    status               text not null default 'open',  -- open / closed
    summary              text,
    started_at           timestamptz not null default now(),
    question_started_at  timestamptz not null default now(),
    closed_at            timestamptz
);
create unique index if not exists discussions_one_open_per_chat on discussions (chat_id) where status = 'open';
create index if not exists chat_history_chat_created_idx on chat_history (chat_id, created_at);

-- Cosine-similarity search over current project memory.
create or replace function match_memory(
    query_embedding vector(768),
    match_threshold float,
    match_count int
)
returns table (id bigint, category text, content text, author text, created_at timestamptz, similarity float)
language sql stable
as $$
    select id, category, content, author, created_at, 1 - (embedding <=> query_embedding) as similarity
    from project_memory
    where superseded_at is null
      and 1 - (embedding <=> query_embedding) > match_threshold
    order by embedding <=> query_embedding
    limit match_count;
$$;

-- The bot uses the service role key, so lock the tables down for everyone else.
alter table bot_config     enable row level security;
alter table chat_history   enable row level security;
alter table project_memory enable row level security;
alter table active_prs     enable row level security;
alter table chat_files     enable row level security;
alter table discussions    enable row level security;
