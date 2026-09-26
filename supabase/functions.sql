-- =============================================================================================
-- REFERENCE ONLY (optional): atomic booking as one Postgres transaction.
--
-- By default SupabaseRepository books with a client-side compare-and-set:
--   update 가용일정 set 예약가능여부='N' where 일정ID=? and 예약가능여부='Y'  (must touch 1 row)
--   insert into 예약정보 ...                                               (else revert + verify)
-- This function does the same lock + insert inside a single transaction, so a crash between
-- the two steps can no longer leave a locked slot without a reservation. Enable it with
-- SupabaseRepository(client, use_rpc=True) after applying this file AND the optional columns
-- 의사.진료가능여부 and 예약정보.일정ID/증상 (the "add column if not exists" block in supabase/schema.sql);
-- the function reads and writes them, so without them every call fails at runtime.
--
-- "Future only" is decided by the database clock (now()), not by the caller.
-- Return value (jsonb):
--   {"ok": true,  "reservation": {<예약정보 row>}}
--   {"ok": false, "reason": "slot_not_found" | "slot_in_past" | "slot_taken" | "patient_not_found"}
-- =============================================================================================

create or replace function public.book_slot(
    p_slot_id    bigint,
    p_patient_id bigint,
    p_symptoms   text default null
)
returns jsonb
language plpgsql
security definer
set search_path = public, pg_temp
as $$
declare
    v_slot  public."가용일정"%rowtype;
    v_name  text;
    v_start timestamptz;
    v_local timestamp := now() at time zone 'Asia/Seoul';
    v_row   public."예약정보"%rowtype;
begin
    -- Row lock: concurrent calls for the same slot queue here instead of racing.
    select * into v_slot from public."가용일정" where "일정ID" = p_slot_id for update;
    if not found then
        return jsonb_build_object('ok', false, 'reason', 'slot_not_found');
    end if;

    if exists (
        select 1 from public."의사" d
        where d."DocID" = v_slot."DocID_응급실포함" and d."진료가능여부" = 'N'
    ) then
        return jsonb_build_object('ok', false, 'reason', 'slot_not_found');   -- no longer offered
    end if;

    v_start := make_timestamptz(
        v_slot."진료년", v_slot."진료월", v_slot."진료일", v_slot."진료시", v_slot."진료분", 0, 'Asia/Seoul'
    );
    if v_start <= now() then
        return jsonb_build_object('ok', false, 'reason', 'slot_in_past');
    end if;

    if v_slot."예약가능여부" <> 'Y' then
        return jsonb_build_object('ok', false, 'reason', 'slot_taken');
    end if;

    select "이름" into v_name from public."환자정보" where "환자ID" = p_patient_id;
    if not found then
        return jsonb_build_object('ok', false, 'reason', 'patient_not_found');
    end if;

    update public."가용일정" set "예약가능여부" = 'N' where "일정ID" = p_slot_id;

    insert into public."예약정보" (
        "환자ID", "환자명", "예약시간", "진료일자", "진료시간", "종료시간", "DocID",
        "예약구분", "예약상태", "예약일자", "수정일자", "일정ID", "증상"
    ) values (
        p_patient_id,
        v_name,
        date_trunc('minute', v_local)::time,
        (v_start at time zone 'Asia/Seoul')::date,
        (v_start at time zone 'Asia/Seoul')::time,
        ((v_start + interval '30 minutes') at time zone 'Asia/Seoul')::time,
        v_slot."DocID_응급실포함",
        '외래 진료',
        '확정',
        v_local::date,
        v_local::date,
        p_slot_id,
        nullif(btrim(p_symptoms), '')
    )
    returning * into v_row;

    return jsonb_build_object('ok', true, 'reservation', to_jsonb(v_row));
exception
    -- The partial unique index on active reservations fired: someone else holds this time.
    -- Everything above is rolled back with the exception block.
    when unique_violation then
        return jsonb_build_object('ok', false, 'reason', 'slot_taken');
end;
$$;

comment on function public.book_slot(bigint, bigint, text) is
    'Atomic, future-only slot booking (lock + reservation insert in one transaction). Service role only.';

-- Only the server (service role) may book; browsers with the anon key may not.
revoke all on function public.book_slot(bigint, bigint, text) from public, anon, authenticated;
grant execute on function public.book_slot(bigint, bigint, text) to service_role;
