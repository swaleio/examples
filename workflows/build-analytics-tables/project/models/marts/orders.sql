with payments as (

    select
        order_id,
        sum(amount) as amount,
        count(*) as payments
    from {{ ref('stg_payments') }}
    group by order_id

)

select
    orders.order_id,
    orders.customer_id,
    orders.order_date,
    orders.status,
    coalesce(payments.amount, 0) as amount,
    coalesce(payments.payments, 0) as payments
from {{ ref('stg_orders') }} as orders
left join payments on payments.order_id = orders.order_id
