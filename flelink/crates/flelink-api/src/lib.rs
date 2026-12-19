//! The `/api` that FLE Studio's web page talks to, in Rust. Stage 0 grows route by route; the Python Studio is the
//! specification and `tests/` compare both servers request by request.
#![allow(clippy::manual_is_multiple_of)] // `is_multiple_of` needs a newer Rust than we promise
pub mod accounts;
pub mod agent;
pub mod cachewatch;
pub mod caldav;
pub mod calendars;
pub mod catalog;
pub mod chats;
pub mod demo;
pub mod desktop;
pub mod downloads;
pub mod engine;
pub mod engines;
pub mod flaghelp;
pub mod found;
pub mod gguf;
pub mod github;
pub mod hf;
pub mod http;
pub mod launch;
pub mod library;
pub mod live;
pub mod local_servers;
pub mod loopguard;
pub mod mcp;
pub mod oauth;
pub mod remote;
pub mod report_time;
pub mod run;
pub mod server;
pub mod settings;
pub mod system;
pub mod tls;
pub mod tools;
pub mod updates;
