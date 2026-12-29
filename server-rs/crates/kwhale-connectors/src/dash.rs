//! DASH (MPD/BTS) and HLS (m3u8) manifest parsing and concurrent segment assembly.

use std::path::Path;
use std::sync::{Arc, OnceLock};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STD;
use regex::Regex;
use roxmltree::{Document, Node};
use serde_json::Value;
use tokio::io::AsyncWriteExt as _;
use tokio::sync::Semaphore;
use url::Url;

use crate::httpcore::HttpCore;
use crate::{ConnectorError, StreamInfo};

fn num_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\$Number(?::?%0(\d+)d)?\$").expect("valid regex"))
}

fn iso_dur_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"^PT(?:(\d+(?:\.\d+)?)H)?(?:(\d+(?:\.\d+)?)M)?(?:(\d+(?:\.\d+)?)S)?$")
            .expect("valid regex")
    })
}

fn ext_x_map_uri_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r#"URI="([^"]+)""#).expect("valid regex"))
}

fn join_url(base: &str, target: &str) -> String {
    if target.starts_with("http://") || target.starts_with("https://") {
        return target.to_owned();
    }
    if let Ok(b) = Url::parse(base)
        && let Ok(j) = b.join(target)
    {
        return j.into();
    }
    target.to_owned()
}

fn expand_template(template: &str, rep_id: &str, number: i64) -> String {
    let out = template.replace("$RepresentationID$", rep_id);
    num_re()
        .replace_all(&out, |caps: &regex::Captures<'_>| {
            if let Some(w) = caps.get(1).and_then(|m| m.as_str().parse::<usize>().ok()) {
                format!("{number:0width$}", width = w)
            } else {
                number.to_string()
            }
        })
        .into_owned()
}

fn iso_seconds(value: Option<&str>) -> f64 {
    let Some(v) = value.map(str::trim).filter(|s| !s.is_empty()) else {
        return 0.0;
    };
    let Some(caps) = iso_dur_re().captures(v) else {
        return 0.0;
    };
    let h = caps
        .get(1)
        .and_then(|m| m.as_str().parse::<f64>().ok())
        .unwrap_or(0.0);
    let m = caps
        .get(2)
        .and_then(|m| m.as_str().parse::<f64>().ok())
        .unwrap_or(0.0);
    let s = caps
        .get(3)
        .and_then(|m| m.as_str().parse::<f64>().ok())
        .unwrap_or(0.0);
    h * 3600.0 + m * 60.0 + s
}

fn pct_decode(s: &str) -> String {
    let mut out = Vec::with_capacity(s.len());
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Decode `data:<mime>[;base64],<payload>` into `(mime, text)`.
pub fn decode_data_uri(uri: &str) -> Result<(String, String), ConnectorError> {
    let Some(rest) = uri.strip_prefix("data:") else {
        return Err(ConnectorError::Upstream {
            connector: "dash".into(),
            message: "not a data URI".into(),
        });
    };
    let (head, payload) = rest
        .split_once(',')
        .ok_or_else(|| ConnectorError::Upstream {
            connector: "dash".into(),
            message: "malformed data URI".into(),
        })?;
    let mime = head.split(';').next().unwrap_or("").to_owned();
    let text = if head.contains(";base64") {
        let bytes = BASE64_STD
            .decode(payload.trim())
            .map_err(|e| ConnectorError::Upstream {
                connector: "dash".into(),
                message: format!("data URI base64 decode failed: {e}"),
            })?;
        String::from_utf8_lossy(&bytes).into_owned()
    } else {
        pct_decode(payload)
    };
    Ok((mime, text))
}

/// Parse a Tidal BTS JSON or DASH MPD XML manifest into an ordered list of segment URLs.
pub fn parse_manifest(manifest_text: &str, base_url: &str) -> Result<Vec<String>, ConnectorError> {
    let text = manifest_text.trim();
    if text.starts_with('{') {
        return parse_bts(text, base_url);
    }
    parse_mpd(text, base_url)
}

fn parse_bts(text: &str, base_url: &str) -> Result<Vec<String>, ConnectorError> {
    let root: Value = serde_json::from_str(text).map_err(|e| ConnectorError::Upstream {
        connector: "dash".into(),
        message: format!("invalid BTS JSON: {e}"),
    })?;
    let Some(reps) = root.get("reps").and_then(Value::as_array) else {
        return Ok(Vec::new());
    };
    let best = reps
        .iter()
        .max_by_key(|r| r.get("urls").and_then(Value::as_array).map_or(0, Vec::len));
    let Some(urls) = best.and_then(|r| r.get("urls")).and_then(Value::as_array) else {
        return Ok(Vec::new());
    };
    Ok(urls
        .iter()
        .filter_map(Value::as_str)
        .map(|u| join_url(base_url, u))
        .collect())
}

fn child_by_name<'a, 'input>(node: Node<'a, 'input>, name: &str) -> Option<Node<'a, 'input>> {
    node.children()
        .find(|c| c.is_element() && c.tag_name().name() == name)
}

fn children_by_name<'a, 'input>(node: Node<'a, 'input>, name: &str) -> Vec<Node<'a, 'input>> {
    node.children()
        .filter(|c| c.is_element() && c.tag_name().name() == name)
        .collect()
}

fn parse_mpd(text: &str, base_url: &str) -> Result<Vec<String>, ConnectorError> {
    let doc = Document::parse(text).map_err(|e| ConnectorError::Upstream {
        connector: "dash".into(),
        message: format!("invalid MPD XML: {e}"),
    })?;
    let root = doc.root_element();
    let mut mpd_base = base_url.to_owned();
    if let Some(base_el) = child_by_name(root, "BaseURL")
        && let Some(t) = base_el.text().map(str::trim).filter(|s| !s.is_empty())
    {
        mpd_base = join_url(base_url, t);
    }

    let mut reps: Vec<Node<'_, '_>> = Vec::new();
    for ads in root
        .descendants()
        .filter(|n| n.is_element() && n.tag_name().name() == "AdaptationSet")
    {
        let mime = ads.attribute("mimeType").unwrap_or("").to_ascii_lowercase();
        let reps_here = children_by_name(ads, "Representation");
        if !reps_here.is_empty() && (mime.is_empty() || mime.contains("audio")) {
            reps.extend(reps_here);
        }
    }
    if reps.is_empty() {
        reps = root
            .descendants()
            .filter(|n| n.is_element() && n.tag_name().name() == "Representation")
            .collect();
    }
    let Some(rep) = reps.into_iter().max_by_key(|r| {
        r.attribute("bandwidth")
            .and_then(|b| b.parse::<i64>().ok())
            .unwrap_or(0)
    }) else {
        return Ok(Vec::new());
    };

    let rep_id = rep.attribute("id").unwrap_or("1");
    let mut rep_base = mpd_base.clone();
    let rep_base_el = child_by_name(rep, "BaseURL");
    if let Some(el) = rep_base_el
        && let Some(t) = el.text().map(str::trim).filter(|s| !s.is_empty())
    {
        rep_base = join_url(&rep_base, t);
    }

    if let Some(seg_list) = child_by_name(rep, "SegmentList") {
        let mut urls = Vec::new();
        if let Some(init) = child_by_name(seg_list, "Initialization")
            && let Some(src) = init.attribute("sourceURL").filter(|s| !s.is_empty())
        {
            urls.push(join_url(&rep_base, src));
        }
        for seg in children_by_name(seg_list, "SegmentURL") {
            if let Some(media) = seg.attribute("media").filter(|s| !s.is_empty()) {
                urls.push(join_url(&rep_base, media));
            }
        }
        return Ok(urls);
    }

    if let Some(seg_tpl) = child_by_name(rep, "SegmentTemplate") {
        let mut urls = Vec::new();
        let init_tpl = seg_tpl.attribute("initialization").unwrap_or("").trim();
        let media_tpl = seg_tpl.attribute("media").unwrap_or("").trim();
        let start = seg_tpl
            .attribute("startNumber")
            .and_then(|s| s.parse::<i64>().ok())
            .unwrap_or(1);
        if !init_tpl.is_empty() {
            urls.push(join_url(
                &rep_base,
                &expand_template(init_tpl, rep_id, start),
            ));
        }
        if !media_tpl.is_empty() {
            if let Some(timeline) = child_by_name(seg_tpl, "SegmentTimeline") {
                let mut number = start;
                for s in children_by_name(timeline, "S") {
                    let repeat = s
                        .attribute("r")
                        .and_then(|r| r.parse::<i64>().ok())
                        .unwrap_or(0);
                    let count = (repeat + 1).max(1);
                    for _ in 0..count {
                        urls.push(join_url(
                            &rep_base,
                            &expand_template(media_tpl, rep_id, number),
                        ));
                        number += 1;
                    }
                }
            } else {
                let seg_dur = seg_tpl
                    .attribute("segmentDuration")
                    .or_else(|| rep.attribute("duration"))
                    .and_then(|s| s.parse::<f64>().ok())
                    .unwrap_or(0.0);
                let timescale = seg_tpl
                    .attribute("timescale")
                    .or_else(|| rep.attribute("timescale"))
                    .and_then(|s| s.parse::<f64>().ok())
                    .filter(|&v| v > 0.0)
                    .unwrap_or(1.0);
                let total = child_by_name(root, "Period")
                    .map(|p| iso_seconds(p.attribute("duration")))
                    .unwrap_or(0.0);
                let count = if seg_dur > 0.0 && total > 0.0 {
                    ((total / (seg_dur / timescale)) as i64).max(1)
                } else {
                    1
                };
                for i in 0..count {
                    urls.push(join_url(
                        &rep_base,
                        &expand_template(media_tpl, rep_id, start + i),
                    ));
                }
            }
        }
        return Ok(urls);
    }

    if let Some(el) = rep_base_el
        && let Some(t) = el.text().map(str::trim).filter(|s| !s.is_empty())
    {
        return Ok(vec![join_url(&mpd_base, t)]);
    }
    if rep_base != mpd_base {
        return Ok(vec![rep_base]);
    }
    Ok(Vec::new())
}

/// Parse an HLS m3u8 playlist into `(urls, is_master)`.
///
/// `#EXT-X-MAP` init segment URIs are placed before media segments so fMP4
/// streams (SoundCloud) stay playable.
pub fn parse_m3u8(text: &str, base_url: &str) -> (Vec<String>, bool) {
    let lines: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    let is_master = lines.iter().any(|l| l.starts_with("#EXT-X-STREAM-INF"));
    let mut init_urls = Vec::new();
    let mut media_urls = Vec::new();
    for line in lines {
        if line.starts_with("#EXT-X-MAP:") {
            if let Some(caps) = ext_x_map_uri_re().captures(line)
                && let Some(m) = caps.get(1)
            {
                init_urls.push(join_url(base_url, m.as_str()));
            }
        } else if !line.starts_with('#') {
            media_urls.push(join_url(base_url, line));
        }
    }
    init_urls.extend(media_urls);
    (init_urls, is_master)
}

/// Download segments with bounded concurrency and concatenate in strict order into `dest`.
pub async fn fetch_concat(
    client: &reqwest::Client,
    urls: &[String],
    dest: &Path,
    concurrency: usize,
) -> Result<(), ConnectorError> {
    if urls.is_empty() {
        return Err(ConnectorError::Upstream {
            connector: "dash".into(),
            message: "no segments to fetch".into(),
        });
    }
    let conc = concurrency.max(1);
    let window = conc * 2;
    let sem = Arc::new(Semaphore::new(conc));

    let mut file = tokio::fs::File::create(dest)
        .await
        .map_err(|e| ConnectorError::Upstream {
            connector: "dash".into(),
            message: format!("failed creating {}: {e}", dest.display()),
        })?;

    for batch in urls.chunks(window) {
        let mut handles = Vec::with_capacity(batch.len());
        for url in batch {
            let client_c = client.clone();
            let sem_c = Arc::clone(&sem);
            let url_c = url.clone();
            handles.push(tokio::spawn(async move {
                let _permit = sem_c
                    .acquire()
                    .await
                    .map_err(|_| ConnectorError::Upstream {
                        connector: "dash".into(),
                        message: "segment semaphore closed".into(),
                    })?;
                let resp = client_c.get(&url_c).send().await.map_err(|e| {
                    let safe = kwhale_core::config::safe_url(&url_c);
                    let clean = e.without_url();
                    tracing::debug!(url = %safe, error = %clean, "dash segment fetch failed");
                    ConnectorError::Upstream {
                        connector: "dash".into(),
                        message: format!("segment fetch failed ({safe}): {clean}"),
                    }
                })?;
                if !resp.status().is_success() {
                    return Err(ConnectorError::Upstream {
                        connector: "dash".into(),
                        message: format!("segment HTTP {}", resp.status()),
                    });
                }
                resp.bytes().await.map_err(|e| ConnectorError::Upstream {
                    connector: "dash".into(),
                    message: format!("segment body read failed: {e}"),
                })
            }));
        }

        for handle in handles {
            let data = match handle.await {
                Ok(Ok(b)) => b,
                Ok(Err(e)) => {
                    let _ = tokio::fs::remove_file(dest).await;
                    return Err(e);
                }
                Err(e) => {
                    let _ = tokio::fs::remove_file(dest).await;
                    return Err(ConnectorError::Upstream {
                        connector: "dash".into(),
                        message: format!("segment task panicked: {e}"),
                    });
                }
            };
            if let Err(e) = file.write_all(&data).await {
                let _ = tokio::fs::remove_file(dest).await;
                return Err(ConnectorError::Upstream {
                    connector: "dash".into(),
                    message: format!("segment write failed: {e}"),
                });
            }
        }
    }

    if let Err(e) = file.flush().await {
        let _ = tokio::fs::remove_file(dest).await;
        return Err(ConnectorError::Upstream {
            connector: "dash".into(),
            message: format!("segment flush failed: {e}"),
        });
    }
    Ok(())
}

/// Assemble a `dash_concat` / `hls_concat` stream into `dest`.
pub async fn assemble_concat(
    httpcore: &HttpCore,
    connector_name: &str,
    info: &StreamInfo,
    dest: &Path,
) -> Result<(), ConnectorError> {
    let urls = if !info.segment_urls.is_empty() {
        info.segment_urls.clone()
    } else if !info.url.is_empty() {
        let (_mime, text) = decode_data_uri(&info.url)?;
        parse_manifest(&text, "")?
    } else {
        Vec::new()
    };
    if urls.is_empty() {
        return Err(ConnectorError::Upstream {
            connector: connector_name.to_owned(),
            message: "empty segment list".into(),
        });
    }
    let client = httpcore.client(connector_name).await;
    fetch_concat(&client, &urls, dest, 4).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_base64_and_url_data_uris() {
        let b64 = BASE64_STD.encode(b"{\"reps\":[]}");
        let (mime, text) = decode_data_uri(&format!("data:application/json;base64,{b64}")).unwrap();
        assert_eq!(mime, "application/json");
        assert_eq!(text, "{\"reps\":[]}");

        let (mime2, text2) = decode_data_uri("data:text/plain,hello%20world").unwrap();
        assert_eq!(mime2, "text/plain");
        assert_eq!(text2, "hello world");
    }

    #[test]
    fn parses_bts_json_manifest() {
        let bts = r#"{"reps":[{"urls":["seg0.flac"]},{"urls":["init.flac","seg1.flac"]}]}"#;
        let urls = parse_manifest(bts, "https://cdn.example/track/").unwrap();
        assert_eq!(
            urls,
            vec![
                "https://cdn.example/track/init.flac",
                "https://cdn.example/track/seg1.flac",
            ]
        );
    }

    #[test]
    fn parses_mpd_segment_list_and_templates() {
        let seg_list = r#"
<MPD xmlns="urn:mpeg:dash:schema:mpd:2011">
  <Period>
    <AdaptationSet mimeType="audio/flac">
      <Representation id="1" bandwidth="900000">
        <SegmentList>
          <Initialization sourceURL="init.mp4"/>
          <SegmentURL media="s1.m4s"/>
          <SegmentURL media="s2.m4s"/>
        </SegmentList>
      </Representation>
    </AdaptationSet>
  </Period>
</MPD>"#;
        let urls = parse_manifest(seg_list, "https://cdn.example/a/").unwrap();
        assert_eq!(
            urls,
            vec![
                "https://cdn.example/a/init.mp4",
                "https://cdn.example/a/s1.m4s",
                "https://cdn.example/a/s2.m4s",
            ]
        );

        let timeline = r#"
<MPD>
  <Period>
    <AdaptationSet mimeType="audio/mp4">
      <Representation id="repA" bandwidth="320000">
        <SegmentTemplate initialization="init_$RepresentationID$.mp4" media="$RepresentationID$_$Number%03d$.m4s" startNumber="1">
          <SegmentTimeline>
            <S d="1000" r="2"/>
          </SegmentTimeline>
        </SegmentTemplate>
      </Representation>
    </AdaptationSet>
  </Period>
</MPD>"#;
        let urls_tl = parse_manifest(timeline, "https://cdn.example/b/").unwrap();
        assert_eq!(
            urls_tl,
            vec![
                "https://cdn.example/b/init_repA.mp4",
                "https://cdn.example/b/repA_001.m4s",
                "https://cdn.example/b/repA_002.m4s",
                "https://cdn.example/b/repA_003.m4s",
            ]
        );

        let no_tl = r#"
<MPD>
  <Period duration="PT10S">
    <AdaptationSet mimeType="audio/mp4">
      <Representation id="r" bandwidth="128000">
        <SegmentTemplate media="seg-$Number$.m4s" startNumber="0" segmentDuration="5000" timescale="1000"/>
      </Representation>
    </AdaptationSet>
  </Period>
</MPD>"#;
        let urls_notl = parse_manifest(no_tl, "https://cdn.example/c/").unwrap();
        assert_eq!(
            urls_notl,
            vec![
                "https://cdn.example/c/seg-0.m4s",
                "https://cdn.example/c/seg-1.m4s",
            ]
        );
    }

    #[test]
    fn parses_m3u8_with_init_map_and_master_detection() {
        let media = r#"#EXTM3U
#EXT-X-MAP:URI="init.mp4"
#EXTINF:4.0,
0.m4s
#EXTINF:4.0,
https://other.cdn/1.m4s
"#;
        let (urls, is_master) = parse_m3u8(media, "https://cf.sndcdn.com/hls/playlist.m3u8");
        assert!(!is_master);
        assert_eq!(
            urls,
            vec![
                "https://cf.sndcdn.com/hls/init.mp4",
                "https://cf.sndcdn.com/hls/0.m4s",
                "https://other.cdn/1.m4s",
            ]
        );

        let master = "#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=256000\nvariant_hq.m3u8\n";
        let (vurls, is_m) = parse_m3u8(master, "https://cf.sndcdn.com/master.m3u8");
        assert!(is_m);
        assert_eq!(vurls, vec!["https://cf.sndcdn.com/variant_hq.m3u8"]);
    }
}
