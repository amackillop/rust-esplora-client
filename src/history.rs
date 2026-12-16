//! An incremental reader for a page of a script's transaction history.
//!
//! Esplora's `/scripthash/:hash/txs` pages give every transaction in full JSON,
//! its witnesses as hex and its P2WSH witness scripts as assembly too, so one
//! valid transaction can take tens of megabytes. [`HistoryReader`] reads a page
//! as it arrives and keeps of each transaction only its [`Txid`], its
//! [`TxStatus`] and its inputs' prevouts, skipping everything else without
//! storing it. The transactions themselves can then be fetched from
//! `/tx/:txid/raw`, whose size has a consensus bound.

use std::fmt;
use std::mem;
use std::str::FromStr;

use bitcoin::hex::FromHex;
use bitcoin::{Amount, BlockHash, OutPoint, ScriptBuf, TxOut, Txid};

use crate::TxStatus;

/// The most transactions an Esplora history page holds: up to 50 unconfirmed
/// and 25 confirmed on the first page, 25 confirmed on each later one.
pub const MAX_HISTORY_PAGE_TXS: usize = 75;

/// The longest scriptPubKey any valid transaction can spend, in bytes.
///
/// Script verification evaluates the spent output's scriptPubKey as a base
/// script, which fails beyond this size (Bitcoin Core `MAX_SCRIPT_SIZE`), so a
/// prevout with a longer script cannot belong to a valid transaction.
pub const MAX_PREVOUT_SCRIPT_SIZE: usize = 10_000;

/// The most inputs a valid transaction can have: each input takes at least 41
/// bytes outside its witness, 164 weight units of a block's 4,000,000.
pub const MAX_TX_INPUTS: usize = 4_000_000 / 164;

/// How deeply the JSON of a history page may nest. Esplora's nests five deep.
const MAX_DEPTH: usize = 32;

/// The longest object key the reader stores; longer keys are none it reads.
const MAX_KEY_LEN: usize = 32;

/// The longest number or literal the reader accepts.
const MAX_SCALAR_LEN: usize = 32;

/// The memory one prevout's place in a transaction's list of prevouts takes,
/// besides its scriptPubKey's bytes.
const PREVOUT_SLOT_BYTES: usize = mem::size_of::<(OutPoint, TxOut)>();

/// A transaction of a history page, as much of it as a wallet needs besides
/// the transaction itself.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HistoryTx {
    /// The transaction's [`Txid`].
    pub txid: Txid,
    /// The transaction's confirmation status.
    pub status: TxStatus,
    /// The outputs its inputs spend.
    pub prevouts: Prevouts,
}

/// The outputs a transaction's inputs spend, as a history page gave them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Prevouts {
    /// Left out: keeping them would have taken the page's prevouts past the
    /// reader's [`HistoryReader::max_page_prevout_bytes`].
    Dropped,
    /// The prevouts of the inputs whose prevout the server gave (a coinbase
    /// input has none).
    Kept(Vec<(OutPoint, TxOut)>),
}

/// Why a history page could not be read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HistoryError {
    /// The page is not valid JSON, or not the shape of a history page, at
    /// this byte offset.
    Syntax {
        /// The offset, in bytes, from the start of the page.
        offset: usize,
    },
    /// The page's JSON nests deeper than the reader allows.
    TooDeep {
        /// The offset, in bytes, from the start of the page.
        offset: usize,
    },
    /// The page holds more transactions than an Esplora history page can.
    TooManyTxs {
        /// The limit, [`MAX_HISTORY_PAGE_TXS`].
        limit: usize,
    },
    /// A transaction lacks a field the reader needs.
    MissingField {
        /// The index of the transaction on the page.
        tx: usize,
        /// The field's name.
        field: &'static str,
    },
    /// A transaction repeats a field the reader keeps.
    DuplicateField {
        /// The index of the transaction on the page.
        tx: usize,
        /// The field's name.
        field: &'static str,
    },
    /// A transaction has more inputs than a valid transaction can,
    /// [`MAX_TX_INPUTS`].
    TooManyInputs {
        /// The index of the transaction on the page.
        tx: usize,
        /// The limit, [`MAX_TX_INPUTS`].
        limit: usize,
    },
    /// A field the reader needs holds a value it cannot use, or one no valid
    /// transaction can have, such as a prevout above 21 million bitcoin.
    InvalidField {
        /// The index of the transaction on the page.
        tx: usize,
        /// The field's name.
        field: &'static str,
    },
    /// An input's prevout has a scriptPubKey longer than any valid
    /// transaction can spend, [`MAX_PREVOUT_SCRIPT_SIZE`] bytes, so the
    /// server's answer cannot be true.
    ImpossiblePrevout {
        /// The spending transaction.
        txid: Txid,
        /// The index of its input.
        input: usize,
    },
    /// A transaction's prevouts take more bytes than the caller allows.
    PrevoutsTooLarge {
        /// The spending transaction.
        txid: Txid,
        /// The limit, in bytes of outpoint, value and scriptPubKey.
        limit: usize,
    },
}

impl fmt::Display for HistoryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for HistoryError {}

/// What the reader expects next inside a container.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Expect {
    /// An object's first key, or its end.
    KeyOrEnd,
    /// An object's key, after a comma.
    Key,
    /// The colon after a key.
    Colon,
    /// A value, in an object after its colon or in an array after a comma.
    Value,
    /// An array's first value, or its end.
    ValueOrEnd,
    /// A comma, or the container's end.
    CommaOrEnd,
}

/// Which part of a history page a container is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Part {
    /// The page's top-level array.
    Page,
    /// A transaction.
    Tx,
    /// A transaction's `status`.
    Status,
    /// A transaction's `vin`.
    Vin,
    /// An input.
    Input,
    /// An input's `prevout`.
    Prevout,
    /// Anything else, which the reader skips.
    Skip,
}

/// A field the reader keeps, by the key it is under.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u16)]
enum Field {
    BlockHash,
    BlockHeight,
    BlockTime,
    Confirmed,
    InputTxid,
    InputVout,
    Prevout,
    ScriptPubKey,
    Status,
    Txid,
    Value,
    Vin,
    /// A key the reader does not keep.
    Other,
}

impl Field {
    fn of(part: Part, key: &[u8]) -> Field {
        match (part, key) {
            (Part::Tx, b"txid") => Field::Txid,
            (Part::Tx, b"status") => Field::Status,
            (Part::Tx, b"vin") => Field::Vin,
            (Part::Status, b"confirmed") => Field::Confirmed,
            (Part::Status, b"block_height") => Field::BlockHeight,
            (Part::Status, b"block_hash") => Field::BlockHash,
            (Part::Status, b"block_time") => Field::BlockTime,
            (Part::Input, b"txid") => Field::InputTxid,
            (Part::Input, b"vout") => Field::InputVout,
            (Part::Input, b"prevout") => Field::Prevout,
            (Part::Prevout, b"scriptpubkey") => Field::ScriptPubKey,
            (Part::Prevout, b"value") => Field::Value,
            _ => Field::Other,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Field::BlockHash => "status.block_hash",
            Field::BlockHeight => "status.block_height",
            Field::BlockTime => "status.block_time",
            Field::Confirmed => "status.confirmed",
            Field::InputTxid => "vin.txid",
            Field::InputVout => "vin.vout",
            Field::Prevout => "vin.prevout",
            Field::ScriptPubKey => "vin.prevout.scriptpubkey",
            Field::Status => "status",
            Field::Txid => "txid",
            Field::Value => "vin.prevout.value",
            Field::Vin => "vin",
            Field::Other => "other",
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Frame {
    part: Part,
    is_object: bool,
    expect: Expect,
    /// The field of the key whose value is being read, in an object.
    field: Field,
    /// The fields the reader keeps that this object has had, one bit each.
    seen: u16,
}

/// A string or scalar being read.
#[derive(Debug)]
enum Token {
    /// Between tokens.
    None,
    /// A string: an object key, or a value of `field`, which is stored when
    /// `keep` is set.
    String {
        is_key: bool,
        field: Field,
        keep: bool,
        /// 1 just after a backslash; 2 to 5 while the four hex digits of a
        /// `\u` escape remain, one fewer each.
        escape: u8,
        bytes: Vec<u8>,
        /// Set once a kept scriptPubKey passes [`MAX_PREVOUT_SCRIPT_SIZE`].
        too_long: bool,
    },
    /// A number or a literal (`true`, `false`, `null`) for `field`.
    Scalar { field: Field, bytes: Vec<u8> },
}

/// An input being read.
#[derive(Debug, Default)]
struct Input {
    txid: Option<Txid>,
    vout: Option<u32>,
    script: Option<ScriptBuf>,
    value: Option<u64>,
    /// The prevout is present (not `null` or missing).
    has_prevout: bool,
    impossible: bool,
}

/// A transaction being read.
#[derive(Debug, Default)]
struct Tx {
    txid: Option<Txid>,
    confirmed: Option<bool>,
    block_height: Option<u32>,
    block_hash: Option<BlockHash>,
    block_time: Option<u64>,
    prevouts: Vec<(OutPoint, TxOut)>,
    prevout_bytes: usize,
    /// The bytes of the scriptPubKeys in `prevouts`.
    prevout_script_bytes: usize,
    prevouts_dropped: bool,
    inputs: usize,
    has_vin: bool,
    impossible_input: Option<usize>,
    prevouts_too_large: bool,
}

/// Reads a history page incrementally, handing each transaction to the
/// caller as soon as its JSON object ends.
#[derive(Debug)]
pub struct HistoryReader {
    max_prevout_bytes: Option<usize>,
    max_page_prevout_bytes: Option<usize>,
    /// The memory the prevouts of the page's transactions read so far take.
    page_prevout_bytes: usize,
    /// Reads one transaction's object, as `/tx/:txid` gives it, not a page.
    single: bool,
    stack: Vec<Frame>,
    token: Token,
    offset: usize,
    started: bool,
    done: bool,
    txs: usize,
    tx: Tx,
    input: Input,
    last_txid: Option<Txid>,
}

/// What a history page held, once read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HistoryPage {
    /// How many transactions the page held.
    pub txs: usize,
    /// The last transaction on the page, the cursor for the next page.
    pub last_txid: Option<Txid>,
}

impl HistoryReader {
    /// A reader that fails a transaction whose prevouts take more than
    /// `max_prevout_bytes` (36 bytes of outpoint, 8 of value and the
    /// scriptPubKey's length for each).
    ///
    /// With `None` it keeps any amount the limits of a valid transaction
    /// allow, up to [`MAX_TX_INPUTS`] prevouts of [`MAX_PREVOUT_SCRIPT_SIZE`]
    /// bytes each, about 245 MB for one transaction a server makes up; set a
    /// limit to bound that.
    pub fn new(max_prevout_bytes: Option<usize>) -> Self {
        HistoryReader {
            max_prevout_bytes,
            max_page_prevout_bytes: None,
            page_prevout_bytes: 0,
            single: false,
            stack: Vec::new(),
            token: Token::None,
            offset: 0,
            started: false,
            done: false,
            txs: 0,
            tx: Tx::default(),
            input: Input::default(),
            last_txid: None,
        }
    }

    /// A reader for one transaction's JSON object, as `/tx/:txid` gives it,
    /// with the same limits as [`HistoryReader::new`].
    pub fn new_tx(max_prevout_bytes: Option<usize>) -> Self {
        HistoryReader {
            single: true,
            ..HistoryReader::new(max_prevout_bytes)
        }
    }

    /// Hold at most `bytes` of memory in the prevouts of the page's
    /// transactions: a slot of `(OutPoint, TxOut)` for each prevout a
    /// transaction's list has room for, the old slots too while a list grows,
    /// and each kept scriptPubKey's bytes. The allocator's own overhead and
    /// the scriptPubKey being read, its hex and its bytes, are not counted.
    ///
    /// A transaction whose prevouts would take the page past it is handed
    /// over with [`Prevouts::Dropped`], its txid and status still read, and
    /// the transactions after it keep theirs while they fit.
    pub fn max_page_prevout_bytes(mut self, bytes: usize) -> Self {
        self.max_page_prevout_bytes = Some(bytes);
        self
    }

    /// Read the next bytes of the page, calling `on_tx` with each transaction
    /// whose JSON object ends within them.
    ///
    /// A transaction handed to `on_tx` belongs to a well-formed page only once
    /// [`HistoryReader::finish`] returns `Ok`: a later byte can still fail the
    /// page.
    pub fn feed(
        &mut self,
        bytes: &[u8],
        on_tx: &mut impl FnMut(HistoryTx),
    ) -> Result<(), HistoryError> {
        for &byte in bytes {
            self.byte(byte, on_tx)?;
            self.offset += 1;
        }
        Ok(())
    }

    /// Finish the page, failing if its JSON did not end.
    pub fn finish(self) -> Result<HistoryPage, HistoryError> {
        if !self.done {
            return Err(HistoryError::Syntax {
                offset: self.offset,
            });
        }
        Ok(HistoryPage {
            txs: self.txs,
            last_txid: self.last_txid,
        })
    }

    fn syntax(&self) -> HistoryError {
        HistoryError::Syntax {
            offset: self.offset,
        }
    }

    fn byte(&mut self, byte: u8, on_tx: &mut impl FnMut(HistoryTx)) -> Result<(), HistoryError> {
        match self.token {
            Token::String { .. } => return self.string_byte(byte),
            Token::Scalar { .. } => {
                if is_scalar_byte(byte) {
                    if let Token::Scalar { ref mut bytes, .. } = self.token {
                        if bytes.len() >= MAX_SCALAR_LEN {
                            return Err(self.syntax());
                        }
                        bytes.push(byte);
                    }
                    return Ok(());
                }
                self.end_scalar()?;
            }
            Token::None => {}
        }
        if is_whitespace(byte) {
            return Ok(());
        }
        if self.done {
            return Err(self.syntax());
        }
        if !self.started {
            self.started = true;
            return match (self.single, byte) {
                (false, b'[') => self.open(Part::Page, false),
                (true, b'{') => self.open(Part::Tx, true),
                _ => Err(self.syntax()),
            };
        }
        let frame = *self.stack.last().ok_or_else(|| self.syntax())?;
        match (frame.expect, byte) {
            (Expect::KeyOrEnd, b'}') | (Expect::ValueOrEnd, b']') => self.close(on_tx),
            (Expect::CommaOrEnd, b'}') if frame.is_object => self.close(on_tx),
            (Expect::CommaOrEnd, b']') if !frame.is_object => self.close(on_tx),
            (Expect::CommaOrEnd, b',') => {
                self.set_expect(if frame.is_object {
                    Expect::Key
                } else {
                    Expect::Value
                });
                Ok(())
            }
            (Expect::KeyOrEnd, b'"') | (Expect::Key, b'"') => {
                self.token = Token::String {
                    is_key: true,
                    field: Field::Other,
                    keep: frame.part != Part::Skip,
                    escape: 0,
                    bytes: Vec::new(),
                    too_long: false,
                };
                Ok(())
            }
            (Expect::Colon, b':') => {
                self.set_expect(Expect::Value);
                Ok(())
            }
            (Expect::Value, _) | (Expect::ValueOrEnd, _) => self.value(frame, byte),
            _ => Err(self.syntax()),
        }
    }

    fn set_expect(&mut self, expect: Expect) {
        if let Some(frame) = self.stack.last_mut() {
            frame.expect = expect;
        }
    }

    /// Start a value in `frame`, whose first byte is `byte`.
    fn value(&mut self, frame: Frame, byte: u8) -> Result<(), HistoryError> {
        let field = if frame.is_object {
            frame.field
        } else {
            Field::Other
        };
        // The part a container value is, from where it sits.
        let child = match (frame.part, frame.is_object, field) {
            (Part::Page, false, _) => Part::Tx,
            (Part::Tx, true, Field::Status) => Part::Status,
            (Part::Tx, true, Field::Vin) => Part::Vin,
            (Part::Vin, false, _) => Part::Input,
            (Part::Input, true, Field::Prevout) => Part::Prevout,
            _ => Part::Skip,
        };
        self.set_expect(Expect::CommaOrEnd);
        // The parts the reader keeps must have the shape Esplora gives them;
        // only a prevout may be `null`, for a coinbase input.
        let shape_ok = match child {
            Part::Tx | Part::Status | Part::Input => byte == b'{',
            Part::Vin => byte == b'[',
            Part::Prevout => byte == b'{' || byte == b'n',
            Part::Page | Part::Skip => true,
        };
        if !shape_ok {
            return Err(self.syntax());
        }
        match byte {
            b'{' => self.open(child, true),
            b'[' => self.open(child, false),
            b'"' => {
                let keep = matches!(
                    field,
                    Field::Txid | Field::BlockHash | Field::InputTxid | Field::ScriptPubKey
                );
                self.token = Token::String {
                    is_key: false,
                    field,
                    keep,
                    escape: 0,
                    bytes: Vec::new(),
                    too_long: false,
                };
                Ok(())
            }
            byte if is_scalar_byte(byte) => {
                self.token = Token::Scalar {
                    field,
                    bytes: vec![byte],
                };
                Ok(())
            }
            _ => Err(self.syntax()),
        }
    }

    fn open(&mut self, part: Part, is_object: bool) -> Result<(), HistoryError> {
        if self.stack.len() >= MAX_DEPTH {
            return Err(HistoryError::TooDeep {
                offset: self.offset,
            });
        }
        // Each transaction and input object starts afresh; a transaction or
        // input that is not an object is a syntax error at its end.
        match part {
            Part::Tx => {
                if self.txs >= MAX_HISTORY_PAGE_TXS {
                    return Err(HistoryError::TooManyTxs {
                        limit: MAX_HISTORY_PAGE_TXS,
                    });
                }
                self.tx = Tx::default();
            }
            Part::Input => self.input = Input::default(),
            Part::Prevout => self.input.has_prevout = true,
            Part::Vin => self.tx.has_vin = true,
            _ => {}
        }
        self.stack.push(Frame {
            part,
            is_object,
            expect: if is_object {
                Expect::KeyOrEnd
            } else {
                Expect::ValueOrEnd
            },
            field: Field::Other,
            seen: 0,
        });
        Ok(())
    }

    fn close(&mut self, on_tx: &mut impl FnMut(HistoryTx)) -> Result<(), HistoryError> {
        let frame = self.stack.pop().ok_or_else(|| self.syntax())?;
        match frame.part {
            Part::Page => self.done = true,
            Part::Tx => {
                let tx = self.end_tx()?;
                self.last_txid = Some(tx.txid);
                self.txs += 1;
                on_tx(tx);
                if self.stack.is_empty() {
                    self.done = true;
                }
            }
            Part::Input => self.end_input()?,
            _ => {}
        }
        Ok(())
    }

    fn end_input(&mut self) -> Result<(), HistoryError> {
        let input = std::mem::take(&mut self.input);
        let index = self.tx.inputs;
        self.tx.inputs += 1;
        if self.tx.inputs > MAX_TX_INPUTS {
            return Err(HistoryError::TooManyInputs {
                tx: self.txs,
                limit: MAX_TX_INPUTS,
            });
        }
        if input.impossible {
            if self.tx.impossible_input.is_none() {
                self.tx.impossible_input = Some(index);
            }
            return Ok(());
        }
        if !input.has_prevout {
            return Ok(());
        }
        let missing = |field: Field| HistoryError::MissingField {
            tx: self.txs,
            field: field.name(),
        };
        let txid = input.txid.ok_or_else(|| missing(Field::InputTxid))?;
        let vout = input.vout.ok_or_else(|| missing(Field::InputVout))?;
        let script = input.script.ok_or_else(|| missing(Field::ScriptPubKey))?;
        let value = input.value.ok_or_else(|| missing(Field::Value))?;
        self.tx.prevout_bytes = self.tx.prevout_bytes.saturating_add(36 + 8 + script.len());
        if let Some(limit) = self.max_prevout_bytes {
            if self.tx.prevout_bytes > limit {
                self.tx.prevouts_too_large = true;
                self.tx.prevouts = Vec::new();
            }
        }
        if self.tx.prevouts_too_large || self.tx.prevouts_dropped {
            return Ok(());
        }
        let prevouts = &mut self.tx.prevouts;
        let capacity = prevouts.capacity();
        let slots = if prevouts.len() < capacity {
            capacity
        } else {
            (capacity * 2).max(4)
        };
        // Growing the list can hold its old slots and new ones at once.
        let held_slots = if slots > capacity {
            capacity + slots
        } else {
            slots
        };
        let script_bytes = self.tx.prevout_script_bytes + script.len();
        let bytes = self
            .page_prevout_bytes
            .saturating_add(held_slots.saturating_mul(PREVOUT_SLOT_BYTES))
            .saturating_add(script_bytes);
        if self
            .max_page_prevout_bytes
            .map_or(false, |budget| bytes > budget)
        {
            self.tx.prevouts_dropped = true;
            self.tx.prevouts = Vec::new();
            self.tx.prevout_script_bytes = 0;
            return Ok(());
        }
        prevouts.reserve_exact(slots - prevouts.len());
        prevouts.push((
            OutPoint::new(txid, vout),
            TxOut {
                value: Amount::from_sat(value),
                script_pubkey: script,
            },
        ));
        self.tx.prevout_script_bytes = script_bytes;
        Ok(())
    }

    fn end_tx(&mut self) -> Result<HistoryTx, HistoryError> {
        let tx = std::mem::take(&mut self.tx);
        let index = self.txs;
        let txid = tx.txid.ok_or(HistoryError::MissingField {
            tx: index,
            field: Field::Txid.name(),
        })?;
        if let Some(input) = tx.impossible_input {
            return Err(HistoryError::ImpossiblePrevout { txid, input });
        }
        if tx.prevouts_too_large {
            return Err(HistoryError::PrevoutsTooLarge {
                txid,
                limit: self.max_prevout_bytes.unwrap_or_default(),
            });
        }
        let confirmed = tx.confirmed.ok_or(HistoryError::MissingField {
            tx: index,
            field: Field::Confirmed.name(),
        })?;
        if !tx.has_vin {
            return Err(HistoryError::MissingField {
                tx: index,
                field: Field::Vin.name(),
            });
        }
        let prevouts = if tx.prevouts_dropped {
            Prevouts::Dropped
        } else {
            self.page_prevout_bytes = self
                .page_prevout_bytes
                .saturating_add(tx.prevouts.capacity().saturating_mul(PREVOUT_SLOT_BYTES))
                .saturating_add(tx.prevout_script_bytes);
            Prevouts::Kept(tx.prevouts)
        };
        Ok(HistoryTx {
            txid,
            status: TxStatus {
                confirmed,
                block_height: tx.block_height,
                block_hash: tx.block_hash,
                block_time: tx.block_time,
            },
            prevouts,
        })
    }

    fn string_byte(&mut self, byte: u8) -> Result<(), HistoryError> {
        let offset = self.offset;
        let (is_key, field, keep, escape, bytes, too_long) = match self.token {
            Token::String {
                is_key,
                field,
                keep,
                ref mut escape,
                ref mut bytes,
                ref mut too_long,
            } => (is_key, field, keep, escape, bytes, too_long),
            _ => return Err(HistoryError::Syntax { offset }),
        };
        match *escape {
            0 => {}
            1 => {
                *escape = match byte {
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => 0,
                    b'u' => 5,
                    _ => return Err(HistoryError::Syntax { offset }),
                };
                return Ok(());
            }
            _ => {
                if !byte.is_ascii_hexdigit() {
                    return Err(HistoryError::Syntax { offset });
                }
                *escape = if *escape == 2 { 0 } else { *escape - 1 };
                return Ok(());
            }
        }
        if byte < 0x20 {
            return Err(HistoryError::Syntax { offset });
        }
        match byte {
            b'\\' => {
                // No field the reader keeps is ever escaped, nor a key it
                // reads; an escaped key is one it does not keep.
                if keep && !is_key {
                    return Err(HistoryError::InvalidField {
                        tx: self.txs,
                        field: field.name(),
                    });
                }
                if is_key {
                    *too_long = true;
                }
                *escape = 1;
                Ok(())
            }
            b'"' => self.end_string(),
            _ if !keep => Ok(()),
            _ if is_key => {
                if bytes.len() < MAX_KEY_LEN + 1 {
                    bytes.push(byte);
                }
                Ok(())
            }
            _ if field == Field::ScriptPubKey => {
                if bytes.len() >= 2 * MAX_PREVOUT_SCRIPT_SIZE {
                    *too_long = true;
                } else {
                    bytes.push(byte);
                }
                Ok(())
            }
            _ => {
                // A txid or block hash: 64 hex characters.
                if bytes.len() >= 64 {
                    return Err(HistoryError::InvalidField {
                        tx: self.txs,
                        field: field.name(),
                    });
                }
                bytes.push(byte);
                Ok(())
            }
        }
    }

    fn end_string(&mut self) -> Result<(), HistoryError> {
        let (is_key, field, keep, bytes, too_long) =
            match std::mem::replace(&mut self.token, Token::None) {
                Token::String {
                    is_key,
                    field,
                    keep,
                    bytes,
                    too_long,
                    ..
                } => (is_key, field, keep, bytes, too_long),
                _ => return Err(self.syntax()),
            };
        if is_key {
            let txs = self.txs;
            if let Some(frame) = self.stack.last_mut() {
                frame.field = if keep && !too_long && bytes.len() <= MAX_KEY_LEN {
                    Field::of(frame.part, &bytes)
                } else {
                    Field::Other
                };
                frame.expect = Expect::Colon;
                if frame.field != Field::Other {
                    let bit = 1u16 << (frame.field as u16);
                    if frame.seen & bit != 0 {
                        return Err(HistoryError::DuplicateField {
                            tx: txs,
                            field: frame.field.name(),
                        });
                    }
                    frame.seen |= bit;
                }
            }
            return Ok(());
        }
        if !keep {
            return Ok(());
        }
        let invalid = || HistoryError::InvalidField {
            tx: self.txs,
            field: field.name(),
        };
        let text = std::str::from_utf8(&bytes).map_err(|_| invalid())?;
        match field {
            Field::Txid => self.tx.txid = Some(Txid::from_str(text).map_err(|_| invalid())?),
            Field::BlockHash => {
                self.tx.block_hash = Some(BlockHash::from_str(text).map_err(|_| invalid())?)
            }
            Field::InputTxid => {
                self.input.txid = Some(Txid::from_str(text).map_err(|_| invalid())?)
            }
            Field::ScriptPubKey if too_long => self.input.impossible = true,
            Field::ScriptPubKey => {
                let script = Vec::<u8>::from_hex(text).map_err(|_| invalid())?;
                self.input.script = Some(ScriptBuf::from(script));
            }
            _ => {}
        }
        Ok(())
    }

    fn end_scalar(&mut self) -> Result<(), HistoryError> {
        let (field, bytes) = match std::mem::replace(&mut self.token, Token::None) {
            Token::Scalar { field, bytes } => (field, bytes),
            _ => return Err(self.syntax()),
        };
        let text = std::str::from_utf8(&bytes).map_err(|_| self.syntax())?;
        if !matches!(text, "true" | "false" | "null") && !is_json_number(text) {
            return Err(self.syntax());
        }
        // A prevout is an object or, for a coinbase input, `null`.
        if field == Field::Prevout && text != "null" {
            return Err(self.syntax());
        }
        let invalid = || HistoryError::InvalidField {
            tx: self.txs,
            field: field.name(),
        };
        match field {
            Field::Confirmed => {
                self.tx.confirmed = Some(match text {
                    "true" => true,
                    "false" => false,
                    _ => return Err(invalid()),
                })
            }
            Field::BlockHeight if text != "null" => {
                self.tx.block_height = Some(text.parse().map_err(|_| invalid())?)
            }
            Field::BlockTime if text != "null" => {
                self.tx.block_time = Some(text.parse().map_err(|_| invalid())?)
            }
            Field::InputVout => self.input.vout = Some(text.parse().map_err(|_| invalid())?),
            Field::Value => {
                let value: u64 = text.parse().map_err(|_| invalid())?;
                if value > Amount::MAX_MONEY.to_sat() {
                    return Err(invalid());
                }
                self.input.value = Some(value);
            }
            _ => {}
        }
        Ok(())
    }
}

/// Whether `text` is a JSON number: `-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?`.
fn is_json_number(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut i = 0;
    let digits = |i: &mut usize| {
        let start = *i;
        while *i < bytes.len() && bytes[*i].is_ascii_digit() {
            *i += 1;
        }
        *i - start
    };
    if bytes.get(i) == Some(&b'-') {
        i += 1;
    }
    match bytes.get(i) {
        Some(b'0') => i += 1,
        Some(b'1'..=b'9') => {
            digits(&mut i);
        }
        _ => return false,
    }
    if bytes.get(i) == Some(&b'.') {
        i += 1;
        if digits(&mut i) == 0 {
            return false;
        }
    }
    if matches!(bytes.get(i), Some(b'e') | Some(b'E')) {
        i += 1;
        if matches!(bytes.get(i), Some(b'+') | Some(b'-')) {
            i += 1;
        }
        if digits(&mut i) == 0 {
            return false;
        }
    }
    i == bytes.len()
}

fn is_whitespace(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\n' | b'\r')
}

fn is_scalar_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'+' | b'.')
}

#[cfg(test)]
mod test {
    use super::*;
    use serde_json::{json, Value};

    const TXID_A: &str = "4a5e1e4baab89f3a32518a88c31bc87f618f76673e2cc77ab2127b7afdeda33b";
    const TXID_B: &str = "0e3e2357e806b6cdb1f70b54c3a3a17b6714ee1f0e68bebb44a74b1efd512098";
    const PREV: &str = "9b0fc92260312ce44e74ef369f5c66bbb85848f2eddd5a7a1cde251e54ccfdd5";
    const HASH: &str = "000000000019d6689c085ae165831e934ff763ae46a2a6c172b3f1b60a8ce26f";

    fn input(prev: &str, vout: u32, script_hex: &str, value: u64) -> Value {
        json!({
            "txid": prev,
            "vout": vout,
            "prevout": {
                "scriptpubkey": script_hex,
                "scriptpubkey_asm": "OP_0 OP_PUSHBYTES_20 00",
                "scriptpubkey_type": "v0_p2wpkh",
                "scriptpubkey_address": "bc1q",
                "value": value
            },
            "scriptsig": "",
            "scriptsig_asm": "",
            "witness": ["aa\"bb", "cc"],
            "is_coinbase": false,
            "sequence": 4294967295u32
        })
    }

    fn tx(txid: &str, vin: Vec<Value>, status: Value) -> Value {
        json!({
            "txid": txid,
            "version": 2,
            "locktime": 0,
            "vin": vin,
            "vout": [{"scriptpubkey": "0014", "scriptpubkey_asm": "x", "value": 1}],
            "size": 100,
            "weight": 400,
            "fee": 10,
            "status": status
        })
    }

    fn confirmed() -> Value {
        json!({"confirmed": true, "block_height": 7, "block_hash": HASH, "block_time": 1700000000u64})
    }

    fn read_in_chunks(
        page: &[u8],
        chunk: usize,
    ) -> Result<(Vec<HistoryTx>, HistoryPage), HistoryError> {
        let mut reader = HistoryReader::new(None);
        let mut txs = Vec::new();
        for part in page.chunks(chunk) {
            reader.feed(part, &mut |tx| txs.push(tx))?;
        }
        Ok((txs, reader.finish()?))
    }

    fn kept(tx: &HistoryTx) -> &[(OutPoint, TxOut)] {
        match &tx.prevouts {
            Prevouts::Dropped => panic!("prevouts dropped"),
            Prevouts::Kept(prevouts) => prevouts,
        }
    }

    fn read(page: &[u8]) -> Result<(Vec<HistoryTx>, HistoryPage), HistoryError> {
        read_in_chunks(page, page.len().max(1))
    }

    fn sample_page() -> Vec<u8> {
        serde_json::to_vec(&json!([
            tx(
                TXID_A,
                vec![input(PREV, 1, "0014aabb", 5000), input(PREV, 2, "51", 7)],
                confirmed()
            ),
            tx(
                TXID_B,
                vec![json!({"txid": PREV, "vout": 0, "prevout": null, "is_coinbase": true})],
                json!({"confirmed": false})
            ),
        ]))
        .unwrap()
    }

    fn expected() -> Vec<HistoryTx> {
        let prev = Txid::from_str(PREV).unwrap();
        vec![
            HistoryTx {
                txid: Txid::from_str(TXID_A).unwrap(),
                status: TxStatus {
                    confirmed: true,
                    block_height: Some(7),
                    block_hash: Some(BlockHash::from_str(HASH).unwrap()),
                    block_time: Some(1_700_000_000),
                },
                prevouts: Prevouts::Kept(vec![
                    (
                        OutPoint::new(prev, 1),
                        TxOut {
                            value: Amount::from_sat(5000),
                            script_pubkey: ScriptBuf::from(vec![0x00, 0x14, 0xaa, 0xbb]),
                        },
                    ),
                    (
                        OutPoint::new(prev, 2),
                        TxOut {
                            value: Amount::from_sat(7),
                            script_pubkey: ScriptBuf::from(vec![0x51]),
                        },
                    ),
                ]),
            },
            HistoryTx {
                txid: Txid::from_str(TXID_B).unwrap(),
                status: TxStatus {
                    confirmed: false,
                    block_height: None,
                    block_hash: None,
                    block_time: None,
                },
                prevouts: Prevouts::Kept(vec![]),
            },
        ]
    }

    #[test]
    fn reads_txids_statuses_and_prevouts() {
        let (txs, page) = read(&sample_page()).unwrap();
        assert_eq!(txs, expected());
        assert_eq!(
            page,
            HistoryPage {
                txs: 2,
                last_txid: Some(Txid::from_str(TXID_B).unwrap())
            }
        );
    }

    #[test]
    fn reads_the_same_however_the_page_is_split() {
        let page = sample_page();
        for chunk in 1..page.len() {
            assert_eq!(
                read_in_chunks(&page, chunk).unwrap().0,
                expected(),
                "chunk {chunk}"
            );
        }
    }

    #[test]
    fn reads_an_empty_page() {
        assert_eq!(
            read(b" [ ] ").unwrap(),
            (
                vec![],
                HistoryPage {
                    txs: 0,
                    last_txid: None
                }
            )
        );
    }

    #[test]
    fn skips_a_large_witness_and_assembly() {
        let mut big = input(PREV, 1, "0014aabb", 5000);
        big["witness"] = json!(["ab".repeat(1_000_000)]);
        big["inner_witnessscript_asm"] = json!("OP_PUSHNUM_NEG1 ".repeat(100_000));
        let page = serde_json::to_vec(&json!([tx(TXID_A, vec![big], confirmed())])).unwrap();
        let (txs, _) = read(&page).unwrap();
        assert_eq!(kept(&txs[0]).len(), 1);
    }

    #[test]
    fn keeps_a_prevout_script_of_the_largest_spendable_size() {
        let script = "51".repeat(MAX_PREVOUT_SCRIPT_SIZE);
        let page = serde_json::to_vec(&json!([tx(
            TXID_A,
            vec![input(PREV, 0, &script, 1)],
            confirmed()
        )]))
        .unwrap();
        let (txs, _) = read(&page).unwrap();
        assert_eq!(
            kept(&txs[0])[0].1.script_pubkey.len(),
            MAX_PREVOUT_SCRIPT_SIZE
        );
    }

    #[test]
    fn fails_a_prevout_script_no_valid_spend_can_have() {
        let script = "51".repeat(MAX_PREVOUT_SCRIPT_SIZE + 1);
        let page = serde_json::to_vec(&json!([tx(
            TXID_A,
            vec![input(PREV, 0, "51", 1), input(PREV, 1, &script, 1)],
            confirmed()
        )]))
        .unwrap();
        assert_eq!(
            read(&page).unwrap_err(),
            HistoryError::ImpossiblePrevout {
                txid: Txid::from_str(TXID_A).unwrap(),
                input: 1
            }
        );
    }

    #[test]
    fn fails_prevouts_past_the_callers_limit() {
        let page = serde_json::to_vec(&json!([tx(
            TXID_A,
            vec![input(PREV, 0, "51", 1), input(PREV, 1, "51", 1)],
            confirmed()
        )]))
        .unwrap();
        // Each prevout takes 36 + 8 + 1 = 45 bytes.
        let mut reader = HistoryReader::new(Some(89));
        assert_eq!(
            reader.feed(&page, &mut |_| {}).unwrap_err(),
            HistoryError::PrevoutsTooLarge {
                txid: Txid::from_str(TXID_A).unwrap(),
                limit: 89
            }
        );
        let mut reader = HistoryReader::new(Some(90));
        let mut txs = Vec::new();
        reader.feed(&page, &mut |tx| txs.push(tx)).unwrap();
        assert_eq!(kept(&txs[0]).len(), 2);
    }

    /// A page of `n` transactions, each spending `inputs` outputs whose
    /// scriptPubKey is one byte.
    fn page_of(n: usize, inputs: usize) -> Vec<u8> {
        let txs = (0..n)
            .map(|_| {
                let vin = (0..inputs).map(|vout| input(PREV, vout as u32, "51", 1));
                tx(TXID_A, vin.collect(), confirmed())
            })
            .collect::<Vec<_>>();
        serde_json::to_vec(&Value::Array(txs)).unwrap()
    }

    fn read_with_page_budget(page: &[u8], budget: usize) -> Vec<HistoryTx> {
        let mut reader = HistoryReader::new(None).max_page_prevout_bytes(budget);
        let mut txs = Vec::new();
        reader.feed(page, &mut |tx| txs.push(tx)).unwrap();
        reader.finish().unwrap();
        txs
    }

    #[test]
    fn keeps_prevouts_that_fit_the_page_budget() {
        // Each transaction's two prevouts take four slots and two script bytes.
        let tx_bytes = 4 * PREVOUT_SLOT_BYTES + 2;
        let txs = read_with_page_budget(&page_of(2, 2), 2 * tx_bytes);
        assert!(txs.iter().all(|tx| kept(tx).len() == 2));
    }

    #[test]
    fn drops_the_prevouts_of_a_transaction_past_the_page_budget() {
        let tx_bytes = 4 * PREVOUT_SLOT_BYTES + 2;
        let txs = read_with_page_budget(&page_of(2, 2), 2 * tx_bytes - 1);
        assert_eq!(kept(&txs[0]).len(), 2);
        assert_eq!(txs[1].prevouts, Prevouts::Dropped);
        assert_eq!(txs[1].txid, Txid::from_str(TXID_A).unwrap());
        assert!(txs[1].status.confirmed);
    }

    #[test]
    fn keeps_later_prevouts_that_fit_after_a_drop() {
        let txs = [
            tx(TXID_A, vec![input(PREV, 0, "51", 1)], confirmed()),
            tx(
                TXID_B,
                vec![input(PREV, 0, "51", 1), input(PREV, 1, "51", 1)],
                confirmed(),
            ),
            tx(TXID_A, vec![input(PREV, 0, "51", 1)], confirmed()),
        ];
        let page = serde_json::to_vec(&json!(txs)).unwrap();
        // Room for the first and last transactions' four slots and one byte
        // each, not for the middle one's four slots and two bytes.
        let txs = read_with_page_budget(&page, 2 * (4 * PREVOUT_SLOT_BYTES + 1));
        assert_eq!(kept(&txs[0]).len(), 1);
        assert_eq!(txs[1].prevouts, Prevouts::Dropped);
        assert_eq!(kept(&txs[2]).len(), 1);
    }

    #[test]
    fn counts_a_growing_lists_old_and_new_slots() {
        // The fifth prevout grows the list from four slots to eight.
        let held = 12 * PREVOUT_SLOT_BYTES + 5;
        let txs = read_with_page_budget(&page_of(1, 5), held);
        assert_eq!(kept(&txs[0]).len(), 5);
        let txs = read_with_page_budget(&page_of(1, 5), held - 1);
        assert_eq!(txs[0].prevouts, Prevouts::Dropped);
    }

    #[test]
    fn fails_past_the_callers_limit_whatever_the_page_budget() {
        let mut reader = HistoryReader::new(Some(89)).max_page_prevout_bytes(0);
        assert_eq!(
            reader.feed(&page_of(1, 2), &mut |_| {}).unwrap_err(),
            HistoryError::PrevoutsTooLarge {
                txid: Txid::from_str(TXID_A).unwrap(),
                limit: 89
            }
        );
    }

    #[test]
    fn fails_a_page_of_more_transactions_than_esplora_serves() {
        let txs = (0..=MAX_HISTORY_PAGE_TXS)
            .map(|_| tx(TXID_A, vec![], confirmed()))
            .collect::<Vec<_>>();
        let page = serde_json::to_vec(&Value::Array(txs)).unwrap();
        assert_eq!(
            read(&page).unwrap_err(),
            HistoryError::TooManyTxs {
                limit: MAX_HISTORY_PAGE_TXS
            }
        );
    }

    #[test]
    fn fails_a_transaction_without_a_txid_or_confirmation() {
        let mut no_txid = tx(TXID_A, vec![], confirmed());
        no_txid.as_object_mut().unwrap().remove("txid");
        assert_eq!(
            read(&serde_json::to_vec(&json!([no_txid])).unwrap()).unwrap_err(),
            HistoryError::MissingField {
                tx: 0,
                field: "txid"
            }
        );
        let page = serde_json::to_vec(&json!([tx(TXID_A, vec![], json!({}))])).unwrap();
        assert_eq!(
            read(&page).unwrap_err(),
            HistoryError::MissingField {
                tx: 0,
                field: "status.confirmed"
            }
        );
    }

    #[test]
    fn fails_an_invalid_txid() {
        let page = serde_json::to_vec(&json!([tx("zz", vec![], confirmed())])).unwrap();
        assert_eq!(
            read(&page).unwrap_err(),
            HistoryError::InvalidField {
                tx: 0,
                field: "txid"
            }
        );
    }

    #[test]
    fn fails_json_that_is_not_a_history_page() {
        for page in [
            &b"{}"[..],
            b"[",
            b"[] x",
            b"[\"abc\"]",
            b"[{\"txid\": 1, \"vin\": {}}]",
            b"[{\"vin\": [1]}]",
            b"[{\"vin\": [{\"prevout\": 5}]}]",
            b"[{\"status\": []}]",
            b"[{\"txid\" 1}]",
            b"[1 2]",
        ] {
            assert!(
                matches!(read(page), Err(HistoryError::Syntax { .. })),
                "{}",
                String::from_utf8_lossy(page)
            );
        }
    }

    #[test]
    fn reads_one_transactions_object() {
        let page = sample_page();
        let value: Value = serde_json::from_slice(&page).unwrap();
        let object = serde_json::to_vec(&value[0]).unwrap();
        let mut reader = HistoryReader::new_tx(None);
        let mut txs = Vec::new();
        reader.feed(&object, &mut |tx| txs.push(tx)).unwrap();
        assert_eq!(reader.finish().unwrap().txs, 1);
        assert_eq!(txs, expected()[..1].to_vec());

        let mut reader = HistoryReader::new_tx(None);
        assert!(matches!(
            reader.feed(&page, &mut |_| {}),
            Err(HistoryError::Syntax { offset: 0 })
        ));
        let mut reader = HistoryReader::new_tx(None);
        let mut twice = object.clone();
        twice.extend_from_slice(&object);
        assert!(matches!(
            reader.feed(&twice, &mut |_| {}),
            Err(HistoryError::Syntax { .. })
        ));
    }

    #[test]
    fn fails_a_repeated_field() {
        let page = br#"[{"txid":"4a5e1e4baab89f3a32518a88c31bc87f618f76673e2cc77ab2127b7afdeda33b","vin":[],"status":{"confirmed":true},"status":{"confirmed":false}}]"#;
        assert_eq!(
            read(page).unwrap_err(),
            HistoryError::DuplicateField {
                tx: 0,
                field: "status"
            }
        );
        let page = br#"[{"vin":[],"status":{"confirmed":true,"confirmed":false}}]"#;
        assert_eq!(
            read(page).unwrap_err(),
            HistoryError::DuplicateField {
                tx: 0,
                field: "status.confirmed"
            }
        );
    }

    #[test]
    fn fails_a_transaction_without_inputs_listed() {
        let mut no_vin = tx(TXID_A, vec![], confirmed());
        no_vin.as_object_mut().unwrap().remove("vin");
        assert_eq!(
            read(&serde_json::to_vec(&json!([no_vin])).unwrap()).unwrap_err(),
            HistoryError::MissingField {
                tx: 0,
                field: "vin"
            }
        );
    }

    #[test]
    fn fails_a_prevout_worth_more_than_all_bitcoin() {
        let page = serde_json::to_vec(&json!([tx(
            TXID_A,
            vec![input(PREV, 0, "51", Amount::MAX_MONEY.to_sat() + 1)],
            confirmed()
        )]))
        .unwrap();
        assert_eq!(
            read(&page).unwrap_err(),
            HistoryError::InvalidField {
                tx: 0,
                field: "vin.prevout.value"
            }
        );
    }

    #[test]
    fn fails_more_inputs_than_a_valid_transaction_can_have() {
        let input = json!({"txid": PREV, "vout": 0, "prevout": null});
        let page = serde_json::to_vec(&json!([tx(
            TXID_A,
            vec![input; MAX_TX_INPUTS + 1],
            confirmed()
        )]))
        .unwrap();
        assert_eq!(
            read(&page).unwrap_err(),
            HistoryError::TooManyInputs {
                tx: 0,
                limit: MAX_TX_INPUTS
            }
        );
    }

    #[test]
    fn fails_numbers_strings_and_literals_json_does_not_allow() {
        let page = |vout: &str| format!(r#"[{{"vin":[{{"vout":{vout}}}]}}]"#);
        for vout in [
            "nan", "NaN", "Infinity", "+1", ".5", "01", "1.", "1e", "tru",
        ] {
            assert!(
                matches!(
                    read(page(vout).as_bytes()),
                    Err(HistoryError::Syntax { .. })
                ),
                "{vout}"
            );
        }
        assert!(matches!(
            read(br#"[{"vin":[{"prevout":nan}]}]"#),
            Err(HistoryError::Syntax { .. })
        ));
        assert!(matches!(
            read(b"[{\"x\":\"\\q\"}]"),
            Err(HistoryError::Syntax { .. })
        ));
        assert!(matches!(
            read(b"[{\"x\":\"a\nb\"}]"),
            Err(HistoryError::Syntax { .. })
        ));
        // Valid escapes in a skipped string, and numbers JSON allows.
        let ok = br#"[{"txid":"4a5e1e4baab89f3a32518a88c31bc87f618f76673e2cc77ab2127b7afdeda33b","vin":[],"status":{"confirmed":true},"note":"\"\\\/\u0041\n","fee":-1.5e+3}]"#;
        assert_eq!(read(ok).unwrap().1.txs, 1);
    }

    #[test]
    fn reads_an_escaped_key_as_one_it_does_not_keep() {
        let page = br#"[{"tx\u0069d":"4a5e1e4baab89f3a32518a88c31bc87f618f76673e2cc77ab2127b7afdeda33b","vin":[],"status":{"confirmed":true}}]"#;
        assert_eq!(
            read(page).unwrap_err(),
            HistoryError::MissingField {
                tx: 0,
                field: "txid"
            }
        );
    }

    #[test]
    fn fails_json_nested_deeper_than_a_history_page() {
        let page = format!(
            "[{{\"x\":{}{}}}]",
            "[".repeat(MAX_DEPTH),
            "]".repeat(MAX_DEPTH)
        );
        assert!(matches!(
            read(page.as_bytes()),
            Err(HistoryError::TooDeep { .. })
        ));
    }
}
