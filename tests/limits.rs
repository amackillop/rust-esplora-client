// SPDX-License-Identifier: MIT OR Apache-2.0

//! # Tests for the client's response limits, against a local one-shot HTTP server

#![cfg(all(feature = "blocking", feature = "async", feature = "tokio"))]

use std::io::{Read, Write};
use std::net::TcpListener;
use std::str::FromStr;
use std::thread;

use bitcoin::Txid;
use esplora_client::{Builder, Error};

const TXID: &str = "4a5e1e4baab89f3a32518a88c31bc87f618f76673e2cc77ab2127b7afdeda33b";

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

fn redirect_to(location: &str) -> Vec<u8> {
    format!("HTTP/1.1 302 Found\r\nLocation: {location}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
        .into_bytes()
}

#[tokio::test]
async fn test_max_redirects_zero_fails_a_redirect() {
    let elsewhere = serve(
        b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n".to_vec(),
        2,
    );
    let target = format!("{elsewhere}/tx/{TXID}/raw");
    let url = serve(redirect_to(&target), 2);
    let txid = Txid::from_str(TXID).unwrap();

    let blocking = Builder::new(&url).max_redirects(0).build_blocking();
    assert!(matches!(
        blocking.get_tx(&txid),
        Err(Error::BitReq(bitreq::Error::TooManyRedirections))
    ));

    let async_client = Builder::new(&url).max_redirects(0).build_async().unwrap();
    assert!(matches!(
        async_client.get_tx(&txid).await,
        Err(Error::BitReq(bitreq::Error::TooManyRedirections))
    ));
}

#[tokio::test]
async fn test_max_raw_response_size_fails_a_larger_body() {
    let body = b"HTTP/1.1 200 OK\r\nContent-Length: 9\r\nConnection: close\r\n\r\n012345678";
    let url = serve(body.to_vec(), 2);
    let txid = Txid::from_str(TXID).unwrap();

    let blocking = Builder::new(&url).max_raw_response_size(8).build_blocking();
    assert!(matches!(
        blocking.get_tx(&txid),
        Err(Error::BitReq(bitreq::Error::BodyOverflow))
    ));

    let async_client = Builder::new(&url)
        .max_raw_response_size(8)
        .build_async()
        .unwrap();
    assert!(matches!(
        async_client.get_tx(&txid).await,
        Err(Error::BitReq(bitreq::Error::BodyOverflow))
    ));
}

#[tokio::test]
async fn test_max_raw_response_size_reads_a_body_of_exactly_the_limit() {
    let body = b"HTTP/1.1 200 OK\r\nContent-Length: 8\r\nConnection: close\r\n\r\n01234567";
    let url = serve(body.to_vec(), 2);
    let txid = Txid::from_str(TXID).unwrap();

    // The body is read and then fails to decode as a transaction.
    let blocking = Builder::new(&url).max_raw_response_size(8).build_blocking();
    assert!(matches!(
        blocking.get_tx(&txid),
        Err(Error::BitcoinEncoding(_))
    ));

    let async_client = Builder::new(&url)
        .max_raw_response_size(8)
        .build_async()
        .unwrap();
    assert!(matches!(
        async_client.get_tx(&txid).await,
        Err(Error::BitcoinEncoding(_))
    ));
}

#[tokio::test]
async fn test_max_error_message_len_cuts_the_error_body() {
    let body =
        b"HTTP/1.1 400 Bad Request\r\nContent-Length: 10\r\nConnection: close\r\n\r\n0123456789";
    let url = serve(body.to_vec(), 2);
    let txid = Txid::from_str(TXID).unwrap();

    let blocking = Builder::new(&url).max_error_message_len(4).build_blocking();
    match blocking.get_tx_status(&txid) {
        Err(Error::HttpResponse { status, message }) => {
            assert_eq!((status, message.as_str()), (400, "0123"))
        }
        other => panic!("expected an HTTP 400 error, got {other:?}"),
    }

    let async_client = Builder::new(&url)
        .max_error_message_len(4)
        .build_async()
        .unwrap();
    match async_client.get_tx_status(&txid).await {
        Err(Error::HttpResponse { status, message }) => {
            assert_eq!((status, message.as_str()), (400, "0123"))
        }
        other => panic!("expected an HTTP 400 error, got {other:?}"),
    }
}

#[tokio::test]
async fn test_max_response_size_fails_a_larger_json_body_and_reads_one_at_the_limit() {
    let txid = Txid::from_str(TXID).unwrap();
    let status = br#"{"confirmed":false}"#;
    let response = |body: &[u8]| {
        let mut response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        )
        .into_bytes();
        response.extend_from_slice(body);
        response
    };

    let url = serve(response(status), 2);
    let blocking = Builder::new(&url)
        .max_response_size(status.len() - 1)
        .build_blocking();
    assert!(matches!(
        blocking.get_tx_status(&txid),
        Err(Error::BitReq(bitreq::Error::BodyOverflow))
    ));
    let async_client = Builder::new(&url)
        .max_response_size(status.len() - 1)
        .build_async()
        .unwrap();
    assert!(matches!(
        async_client.get_tx_status(&txid).await,
        Err(Error::BitReq(bitreq::Error::BodyOverflow))
    ));

    let url = serve(response(status), 2);
    let blocking = Builder::new(&url)
        .max_response_size(status.len())
        .build_blocking();
    assert!(!blocking.get_tx_status(&txid).unwrap().confirmed);
    let async_client = Builder::new(&url)
        .max_response_size(status.len())
        .build_async()
        .unwrap();
    assert!(!async_client.get_tx_status(&txid).await.unwrap().confirmed);
}
