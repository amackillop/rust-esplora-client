//! Tests for `scripthash_history`, against a local one-shot HTTP server

#![cfg(all(feature = "blocking", feature = "async", feature = "tokio"))]

use std::io::{Read, Write};
use std::net::TcpListener;
use std::str::FromStr;
use std::thread;

use bitcoin::{Amount, ScriptBuf, Txid};
use esplora_client::history::{
    HistoryError, HistoryPage, HistoryTx, Prevouts, MAX_PREVOUT_SCRIPT_SIZE,
};
use esplora_client::{Builder, Error};

const TXID: &str = "4a5e1e4baab89f3a32518a88c31bc87f618f76673e2cc77ab2127b7afdeda33b";
const PREV: &str = "9b0fc92260312ce44e74ef369f5c66bbb85848f2eddd5a7a1cde251e54ccfdd5";

/// Serves `response` to each of `connections` connections, after reading the
/// request headers, and returns the server's base URL.
fn serve(response: Vec<u8>, connections: usize) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    thread::spawn(move || {
        for stream in listener.incoming().take(connections) {
            let mut stream = stream.unwrap();
            let mut request = Vec::new();
            let mut byte = [0u8; 1];
            while !request.ends_with(b"\r\n\r\n") && stream.read(&mut byte).unwrap() == 1 {
                request.push(byte[0]);
            }
            stream.write_all(&response).unwrap();
        }
    });
    url
}

/// A history page of one unconfirmed transaction with one input, whose
/// prevout script is `script_hex` and whose witness is `witness_bytes` long.
fn page(script_hex: &str, witness_bytes: usize) -> String {
    format!(
        r#"[{{"txid":"{TXID}","version":2,"locktime":0,"vin":[{{"txid":"{PREV}","vout":3,"prevout":{{"scriptpubkey":"{script_hex}","scriptpubkey_asm":"OP_1","scriptpubkey_type":"unknown","value":1234}},"scriptsig":"","scriptsig_asm":"","witness":["{}"],"is_coinbase":false,"sequence":0}}],"vout":[],"size":1,"weight":4,"fee":0,"status":{{"confirmed":false}}}}]"#,
        "ab".repeat(witness_bytes)
    )
}

fn with_length(body: &str) -> Vec<u8> {
    format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .into_bytes()
}

/// `body` sent with chunked transfer encoding, in chunks of `size` bytes.
fn chunked(body: &str, size: usize) -> Vec<u8> {
    let mut response =
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n".to_vec();
    for chunk in body.as_bytes().chunks(size) {
        response.extend_from_slice(format!("{:x}\r\n", chunk.len()).as_bytes());
        response.extend_from_slice(chunk);
        response.extend_from_slice(b"\r\n");
    }
    response.extend_from_slice(b"0\r\n\r\n");
    response
}

fn check(txs: &[HistoryTx], page: HistoryPage) {
    let txid = Txid::from_str(TXID).unwrap();
    assert_eq!(
        page,
        HistoryPage {
            txs: 1,
            last_txid: Some(txid)
        }
    );
    assert_eq!(txs.len(), 1);
    assert_eq!(txs[0].txid, txid);
    assert!(!txs[0].status.confirmed);
    let prevouts = match &txs[0].prevouts {
        Prevouts::Dropped => panic!("prevouts dropped"),
        Prevouts::Kept(prevouts) => prevouts,
    };
    let (outpoint, txout) = &prevouts[0];
    assert_eq!(
        (outpoint.txid, outpoint.vout),
        (Txid::from_str(PREV).unwrap(), 3)
    );
    assert_eq!(txout.value, Amount::from_sat(1234));
    assert_eq!(txout.script_pubkey, ScriptBuf::from(vec![0x51]));
}

#[tokio::test]
async fn test_scripthash_history_reads_txids_statuses_and_prevouts() {
    let script = ScriptBuf::from(vec![0x51]);
    for response in [
        with_length(&page("51", 1)),
        chunked(&page("51", 300_000), 7_000),
    ] {
        let url = serve(response, 2);

        let mut txs = Vec::new();
        let blocking = Builder::new(&url).build_blocking();
        let page = blocking
            .scripthash_history(&script, None, |tx| txs.push(tx))
            .unwrap();
        check(&txs, page);

        let mut txs = Vec::new();
        let async_client = Builder::new(&url).build_async().unwrap();
        let page = async_client
            .scripthash_history(&script, None, |tx| txs.push(tx))
            .await
            .unwrap();
        check(&txs, page);
    }
}

#[tokio::test]
async fn test_scripthash_history_fails_a_prevout_no_valid_spend_can_have() {
    let script = ScriptBuf::from(vec![0x51]);
    let url = serve(
        with_length(&page(&"51".repeat(MAX_PREVOUT_SCRIPT_SIZE + 1), 1)),
        2,
    );
    let impossible = HistoryError::ImpossiblePrevout {
        txid: Txid::from_str(TXID).unwrap(),
        input: 0,
    };

    let blocking = Builder::new(&url).build_blocking();
    match blocking.scripthash_history(&script, None, |_| {}) {
        Err(Error::History(e)) => assert_eq!(e, impossible),
        other => panic!("expected an impossible prevout, got {other:?}"),
    }

    let async_client = Builder::new(&url).build_async().unwrap();
    match async_client.scripthash_history(&script, None, |_| {}).await {
        Err(Error::History(e)) => assert_eq!(e, impossible),
        other => panic!("expected an impossible prevout, got {other:?}"),
    }
}

#[tokio::test]
async fn test_get_tx_summary_reads_one_transaction_or_none() {
    let txid = Txid::from_str(TXID).unwrap();
    let page = page("51", 1_000);
    // The page's only element, as `/tx/:txid` gives it.
    let object = &page[1..page.len() - 1];
    let url = serve(with_length(object), 2);

    let blocking = Builder::new(&url).build_blocking();
    let summary = blocking.get_tx_summary(&txid).unwrap().unwrap();
    check(
        std::slice::from_ref(&summary),
        HistoryPage {
            txs: 1,
            last_txid: Some(txid),
        },
    );

    let async_client = Builder::new(&url).build_async().unwrap();
    let summary = async_client.get_tx_summary(&txid).await.unwrap().unwrap();
    check(
        std::slice::from_ref(&summary),
        HistoryPage {
            txs: 1,
            last_txid: Some(txid),
        },
    );

    let not_found = b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
    let url = serve(not_found.to_vec(), 2);
    assert_eq!(
        Builder::new(&url)
            .build_blocking()
            .get_tx_summary(&txid)
            .unwrap(),
        None
    );
    let async_client = Builder::new(&url).build_async().unwrap();
    assert_eq!(async_client.get_tx_summary(&txid).await.unwrap(), None);
}

#[tokio::test]
async fn test_scripthash_history_fails_prevouts_past_the_builders_limit() {
    let script = ScriptBuf::from(vec![0x51]);
    let url = serve(with_length(&page("51", 1)), 2);
    // The one prevout takes 36 + 8 + 1 = 45 bytes.
    let too_large = HistoryError::PrevoutsTooLarge {
        txid: Txid::from_str(TXID).unwrap(),
        limit: 44,
    };

    let blocking = Builder::new(&url)
        .max_history_prevout_bytes(44)
        .build_blocking();
    match blocking.scripthash_history(&script, None, |_| {}) {
        Err(Error::History(e)) => assert_eq!(e, too_large),
        other => panic!("expected prevouts too large, got {other:?}"),
    }

    let async_client = Builder::new(&url)
        .max_history_prevout_bytes(44)
        .build_async()
        .unwrap();
    match async_client.scripthash_history(&script, None, |_| {}).await {
        Err(Error::History(e)) => assert_eq!(e, too_large),
        other => panic!("expected prevouts too large, got {other:?}"),
    }
}

#[tokio::test]
async fn test_scripthash_history_drops_prevouts_past_the_builders_page_budget() {
    let script = ScriptBuf::from(vec![0x51]);
    let url = serve(with_length(&page("51", 1)), 2);
    let txid = Txid::from_str(TXID).unwrap();

    let mut txs = Vec::new();
    let blocking = Builder::new(&url)
        .max_history_page_prevout_bytes(0)
        .build_blocking();
    blocking
        .scripthash_history(&script, None, |tx| txs.push(tx))
        .unwrap();
    let async_client = Builder::new(&url)
        .max_history_page_prevout_bytes(0)
        .build_async()
        .unwrap();
    async_client
        .scripthash_history(&script, None, |tx| txs.push(tx))
        .await
        .unwrap();

    assert_eq!(txs.len(), 2);
    for tx in txs {
        assert_eq!((tx.txid, tx.prevouts), (txid, Prevouts::Dropped));
        assert!(!tx.status.confirmed);
    }
}
