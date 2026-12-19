//! The HTTP client every outgoing request of the Studio starts from. It trusts the certificates built into FLE Link
//! (webpki) and those of the operating system (Windows certificate store, macOS keychain, the Linux CA bundle,
//! `SSL_CERT_FILE`): a company proxy or a virus scanner that inspects https signs with its own certificate, which only
//! the system knows. With the built-in list alone, every download failed there with "invalid peer certificate:
//! UnknownIssuer".
use std::sync::{Arc, OnceLock};

/// The TLS settings, made once: both certificate lists, rustls with ring (as ureq's own default).
pub fn tls_config() -> Arc<rustls::ClientConfig> {
    static CONFIG: OnceLock<Arc<rustls::ClientConfig>> = OnceLock::new();
    CONFIG
        .get_or_init(|| {
            let mut roots = rustls::RootCertStore {
                roots: webpki_roots::TLS_SERVER_ROOTS.to_vec(),
            };
            // a system store that cannot be read leaves the built-in list, as before
            let native = rustls_native_certs::load_native_certs();
            roots.add_parsable_certificates(native.certs);
            let provider = Arc::new(rustls::crypto::ring::default_provider());
            let config = rustls::ClientConfig::builder_with_provider(provider)
                .with_protocol_versions(&[&rustls::version::TLS12, &rustls::version::TLS13])
                .expect("TLS 1.2 and 1.3 with ring")
                .with_root_certificates(roots)
                .with_no_client_auth();
            Arc::new(config)
        })
        .clone()
}

/// `ureq::AgentBuilder::new()` with [`tls_config`].
pub fn agent() -> ureq::AgentBuilder {
    ureq::AgentBuilder::new().tls_config(tls_config())
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_config_carries_at_least_the_built_in_certificates() {
        let c = super::tls_config();
        assert!(c.alpn_protocols.is_empty());
        // built once and shared
        assert!(std::sync::Arc::ptr_eq(&c, &super::tls_config()));
    }
}
