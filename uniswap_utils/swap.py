"""
Uniswap V3 swap simulator: replays a swap tick-by-tick against a `State`
(passive liquidity) plus an optional JIT `Position`, using Q96 integer
arithmetic for precision and speed (see package README for rationale vs.
`Decimal`).

`Swap.simulate()` is the core scoring primitive called by both optimizers
(`optimization/utility.py`) to evaluate how much fee revenue / price impact a
candidate JIT position would produce. Caches passive-liquidity conversion and
tick->sqrt-price lookups per `Swap` instance, invalidated on `update_state`.
"""

from decimal import Decimal
from uniswap_utils.position import Position
from uniswap_utils.state import State
from uniswap_utils.utils import tick_from_sqrt_price

class Swap:
    def __init__(self, amount_in, zeroForOne, state):
        self.amount_in = amount_in
        self.zeroForOne = zeroForOne
        self.state = state

    def update_state(self, state: State):
        self.state = state
        return self.state

    def zeroForOneSwap(self, remaining_in, current_sqrtP, target_sqrtP, L, boundary_tick=None):

        fee_rate = Decimal(str(self.state.fee_rate))

        gross_in = remaining_in * (1 - fee_rate)
        feeAmount = remaining_in - gross_in
        available_in = L * (1 / target_sqrtP - 1 / current_sqrtP)
        if available_in > gross_in:
            actual_in = gross_in
            inv_future_sqrtP = 1 / current_sqrtP + actual_in / L
            future_sqrtP = 1 / inv_future_sqrtP
            remaining_in = Decimal("0")
            next_tick = tick_from_sqrt_price(future_sqrtP, self.state.dec0,self.state.dec1)
        else:
            actual_in = available_in
            future_sqrtP = target_sqrtP
            feeAmount = actual_in * fee_rate / (1-fee_rate)
            remaining_in = remaining_in - (actual_in / (1-fee_rate))
            # boundary_tick is the tick get_next_tick aimed for (= lower_tick).
            # tick_from_sqrt_price(sqrt(boundary_tick)) == boundary_tick - 1 always,
            # so the original formula gave boundary_tick - 1 - 1 = boundary_tick - 2.
            if boundary_tick is not None:
                next_tick = boundary_tick - 2
            else:
                next_tick = tick_from_sqrt_price(future_sqrtP, self.state.dec0,self.state.dec1) - 1
        amount_out = (current_sqrtP - future_sqrtP ) * L
        return remaining_in, future_sqrtP, next_tick, amount_out, feeAmount

    def oneForZeroSwap(self, remaining_in, current_sqrtP, target_sqrtP, L, boundary_tick=None):

        fee_rate = Decimal(str(self.state.fee_rate))

        gross_in = remaining_in * (1 - fee_rate)
        feeAmount = remaining_in - gross_in

        available_in = L * (target_sqrtP - current_sqrtP)

        if available_in > gross_in:
            actual_in = gross_in
            future_sqrtP = current_sqrtP + (actual_in) / L
            remaining_in = Decimal("0")
            next_tick = tick_from_sqrt_price(future_sqrtP, self.state.dec0,self.state.dec1)
        else:
            actual_in = available_in
            future_sqrtP = target_sqrtP
            feeAmount = actual_in * fee_rate / (1-fee_rate)
            remaining_in = remaining_in - (actual_in / (1-fee_rate))
            # boundary_tick is the tick get_next_tick aimed for (= lower_tick + ts).
            # tick_from_sqrt_price(sqrt(boundary_tick)) == boundary_tick - 1 always,
            # so the original formula gave boundary_tick - 1 + 1 = boundary_tick.
            if boundary_tick is not None:
                next_tick = boundary_tick
            else:
                next_tick = tick_from_sqrt_price(future_sqrtP, self.state.dec0,self.state.dec1) + 1

        amount_out = (1 / current_sqrtP - 1 / future_sqrtP) * L
        return remaining_in, future_sqrtP, next_tick, amount_out, feeAmount

    def simulate(self, position: list[Position] | Position, *, exact_output=False, amount_out=None, diagnostics=False, psi=1.0) -> dict:
        """Experimental integer evaluator with optional exact-output and raw diagnostics.

        Keeps the historical dictionary return contract. The library State API
        provides human-unit prices/liquidity, not exact on-chain sqrtPriceX96;
        hence exact parity with chain data is NOT guaranteed at conversion.
        """
        from decimal import Decimal, ROUND_FLOOR
        from math import isqrt, isfinite, isclose
        psi = float(psi)
        if not isfinite(psi) or not 0 < psi <= 1:
            raise ValueError("psi must satisfy 0 < psi <= 1")
        proportional = isclose(psi, 1.0)

        Q = 1 << 96
        DEN = 1_000_000
        positions = [position] if isinstance(position, Position) else list(position)
        ts = self.state.tick_space
        if ts <= 0:
            raise ValueError('tick_space must be positive')
        dec0, dec1 = self.state.dec0, self.state.dec1
        fee = int(Decimal(str(self.state.fee_rate)) * DEN)
        if not 0 <= fee < DEN:
            raise ValueError('fee rate out of range')
        def ceildiv(a, b):
            return -(-a // b)
        def scaled_int(value, exponent):
            return int((Decimal(str(value)) * (Decimal(10) ** exponent)).to_integral_value(rounding=ROUND_FLOOR))
        def tick_sqrt(tick):
            # Exact Uniswap v3 TickMath constants and rounding.
            constants = (0xfffcb933bd6fad37aa2d162d1a594001,0xfff97272373d413259a46990580e213a,0xfff2e50f5f656932ef12357cf3c7fdcc,0xffe5caca7e10e4e61c3624eaa0941cd0,0xffcb9843d60f6159c9db58835c926644,0xff973b41fa98c081472e6896dfb254c0,0xff2ea16466c96a3843ec78b326b52861,0xfe5dee046a99a2a811c461f1969c3053,0xfcbe86c7900a88aedcffc83b479aa3a4,0xf987a7253ac413176f2b074cf7815e54,0xf3392b0822b70005940c7a398e4b70f3,0xe7159475a2c29b7443b29c7fa6e889d9,0xd097f3bdfd2022b8845ad8f792aa5825,0xa9f746462d870fdf8a65dc1f90e061e5,0x70d869a156d2a1b890bb3df62baf32f7,0x31be135f97d08fd981231505542fcfa6,0x9aa508b5b7a84e1c677de54f3e99bc9,0x5d6af8dedb81196699c329225ee604,0x2216e584f5fa1ea926041bedfe98,0x48a170391f7dc42444e8fa2)
            a=abs(tick)
            if a>887272: raise ValueError('tick out of range')
            r=1<<128
            for j,c in enumerate(constants):
                if a & (1<<j): r=(r*c)>>128
            if tick>0: r=((1<<256)-1)//r
            return (r>>32)+(1 if r & ((1<<32)-1) else 0)
        # Library sqrt price includes decimal adjustment. Convert with Decimal
        # rather than float; input itself may already be rounded upstream.
        adj = (Decimal(10) ** (Decimal(dec1-dec0)/2))
        p = (int(self.state.raw_sqrt_x96) if self.state.raw_sqrt_x96 is not None else
             int((Decimal(str(self.state.price_sqrt))*adj*Q).to_integral_value(rounding=ROUND_FLOOR)))
        if p<=0: raise ValueError('invalid starting sqrt price')
        scale = Decimal(10) ** (Decimal(dec0+dec1)/2)
        def raw_liq(v): return int((Decimal(str(v))*scale).to_integral_value(rounding=ROUND_FLOOR))
        passive = (dict(self.state.passive_raw) if self.state.passive_raw is not None else
                   {k:raw_liq(v) for k,v in self.state.passive_dict.items()})
        jit={}
        for pos in positions:
            for k,v in pos.to_dict(ts).items():
                jit[k]=jit.get(k,0)+raw_liq(v)
        # No float log: integer TickMath binary search, including boundary ties.
        def tick_at(price):
            lo,hi=-887272,887272
            while lo<hi:
                mid=(lo+hi+1)//2
                if tick_sqrt(mid)<=price: lo=mid
                else: hi=mid-1
            return lo
        tick=tick_at(p)
        dec_in=dec0 if self.zeroForOne else dec1
        dec_out=dec1 if self.zeroForOne else dec0
        if exact_output:
            if amount_out is None:
                raise ValueError('exact_output=True requires amount_out in human output-token units')
            remaining=scaled_int(amount_out,dec_out)
        else:
            remaining=scaled_int(self.amount_in,dec_in)
        if remaining<0: raise ValueError('negative amount')
        fee_passive=fee_jit=output=gross_input=0
        steps=0
        while remaining:
            steps+=1
            if steps>200000: raise RuntimeError('swap did not converge')
            active=(tick//ts)*ts
            lp=passive.get(active,0); lj=jit.get(active,0); L=lp+lj
            if L<=0: raise ValueError(f'no active liquidity at tick {active}')
            boundary=active if self.zeroForOne else active+ts
            target=tick_sqrt(boundary)
            if self.zeroForOne and target>=p:
                tick=boundary-1
                continue
            if not self.zeroForOne and target<=p:
                tick=boundary
                continue
            available=remaining*(DEN-fee)//DEN if not exact_output else None
            if self.zeroForOne:
                max_net=ceildiv((L<<96)*(p-target),p*target)
                if exact_output:
                    max_out=L*(p-target)//Q
                    if remaining>=max_out:
                        nxt=target
                    else:
                        nxt=p-ceildiv(remaining*Q,L)
                    step_out=L*(p-nxt)//Q
                    net=ceildiv((L<<96)*(p-nxt),p*nxt)
                    step_fee=ceildiv(net*fee,DEN-fee)
                elif available>=max_net:
                    nxt=target; net=max_net; step_fee=ceildiv(net*fee,DEN-fee)
                    step_out=L*(p-nxt)//Q
                else:
                    net=available; nxt=ceildiv(L*Q*p,L*Q+net*p); step_fee=remaining-net
                    step_out=L*(p-nxt)//Q
            else:
                max_net=ceildiv(L*(target-p),Q)
                if exact_output:
                    max_out=((L<<96)*(target-p))//(target*p)
                    if remaining>=max_out:
                        nxt=target
                    else:
                        # For token0 output, round the new sqrt price upward.
                        numerator=L*Q*p
                        denominator=L*Q-remaining*p
                        if denominator<=0: raise ValueError('output exceeds available liquidity')
                        nxt=ceildiv(numerator,denominator)
                    step_out=((L<<96)*(nxt-p))//(nxt*p)
                    net=ceildiv(L*(nxt-p),Q)
                    step_fee=ceildiv(net*fee,DEN-fee)
                elif available>=max_net:
                    nxt=target; net=max_net; step_fee=ceildiv(net*fee,DEN-fee)
                    step_out=((L<<96)*(nxt-p))//(nxt*p)
                else:
                    net=available; nxt=p+net*Q//L; step_fee=remaining-net
                    step_out=((L<<96)*(nxt-p))//(nxt*p)
            if not exact_output and net+step_fee>remaining: raise ArithmeticError('step exceeds input')
            if exact_output and step_out>remaining: raise ArithmeticError('step exceeds output target')
            if nxt==p and step_out==0: raise RuntimeError('no price movement')
            if proportional:
                step_jit_fee = step_fee*lj//L
            elif lj == 0:
                step_jit_fee = 0
            elif lp == 0:
                step_jit_fee = step_fee
            else:
                from decimal import localcontext
                with localcontext() as ctx:
                    ctx.prec = 90
                    ratio = (Decimal(lj)/Decimal(lp)) ** Decimal(str(psi))
                    step_jit_fee = int(Decimal(step_fee)*ratio/(1+ratio))
            fee_jit += step_jit_fee
            fee_passive += step_fee-step_jit_fee
            output+=step_out
            gross_input+=net+step_fee
            remaining-=step_out if exact_output else net+step_fee
            p=nxt
            if p==target:
                tick=boundary-1 if self.zeroForOne else boundary
            else:
                tick=tick_at(p)
                break
        result = {
            'final_sqrt_price': float((Decimal(p)/Q)/adj),
            'final_tick': tick,
            'output_amount': float(Decimal(output)/(Decimal(10)**dec_out)),
            'fees_passive_lp': float(Decimal(fee_passive)/(Decimal(10)**dec_in)),
            'fees_jit_lp': float(Decimal(fee_jit)/(Decimal(10)**dec_in)),
        }
        if diagnostics:
            result['raw_diagnostics'] = {
                'sqrtPriceX96': p, 'amount_in_raw': gross_input,
                'amount_out_raw': output, 'fee_passive_raw': fee_passive,
                'fee_jit_raw': fee_jit, 'remaining_raw': remaining,
                'exact_output': bool(exact_output), 'steps': steps,
                'raw_state_supplied': self.state.raw_sqrt_x96 is not None and self.state.passive_raw is not None,
            }
        return result

    def get_gross_amount_in(self):
        return self.amount_in * (1 - self.state.fee_rate)

    def __repr__(self):
        return str(self.__dict__)