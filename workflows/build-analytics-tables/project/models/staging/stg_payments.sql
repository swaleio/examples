select
    id as payment_id,
    order_id,
    payment_method,
    -- The raw amounts are in cents.
    amount / 100.0 as amount
from {{ source('raw', 'raw_payments') }}
