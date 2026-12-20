with orders as (

    select
        customer_id,
        count(*) as orders,
        min(order_date) as first_order,
        max(order_date) as latest_order,
        sum(amount) as lifetime_value
    from {{ ref('orders') }}
    group by customer_id

)

select
    customers.customer_id,
    customers.first_name,
    customers.last_name,
    coalesce(orders.orders, 0) as orders,
    orders.first_order,
    orders.latest_order,
    coalesce(orders.lifetime_value, 0) as lifetime_value
from {{ ref('stg_customers') }} as customers
left join orders on orders.customer_id = customers.customer_id
