pub struct OrderSlot {
    pub price_ticks: i64,
    pub remaining_qty: u64,
}

impl OrderSlot {
    pub fn apply_fill(&mut self, qty: u64) -> u64 {
        let filled = qty.min(self.remaining_qty);
        self.remaining_qty -= filled;
        filled
    }
}

pub fn match_limit_order(book: &mut [OrderSlot], mut qty: u64, limit_ticks: i64) -> u64 {
    let mut total_filled = 0;
    for slot in book.iter_mut() {
        if qty == 0 || slot.price_ticks > limit_ticks {
            break;
        }
        let filled = slot.apply_fill(qty);
        qty -= filled;
        total_filled += filled;
    }
    total_filled
}
