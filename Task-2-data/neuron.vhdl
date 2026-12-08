library IEEE;
use IEEE.STD_LOGIC_1164.ALL;
use IEEE.numeric_std.ALL;

entity neuron is
    generic (
        INPUT_WIDTH   : integer     := 8;  -- Input data width
        INPUT_BITS    : integer     := 1;
        WEIGHT_BITS   : integer     := 1;
        THRESHOLD     : integer     := 4
    );
    port (
        clk     : in std_logic;               -- Clock
        reset   : in std_logic;               -- Reset signal
        start   : in std_logic;               -- Start signal
        input   : in std_logic_vector(INPUT_BITS * INPUT_WIDTH - 1 downto 0) := (others => '0');  -- Input 
        weights : in std_logic_vector(INPUT_WIDTH * WEIGHT_BITS - 1 downto 0) := (others => '0');  -- Weight data
        weighted_sum : out integer := 0;
        done    : out std_logic := '0';
        output  : out std_logic := '0'              -- Neuron output
    );
end neuron;

architecture Behavioral of neuron is
    signal product : integer;
    signal xnor_prod : std_logic_vector(7 downto 0) := (others=>'0');
    type state is (idle, mult, sum, act);
    signal current_state, next_state : state;           -- for setting current and next state
    signal index : integer range 0 to INPUT_WIDTH := 0; -- index used for multiplication in case INPUT_BITS > 1
begin
    --Updating the current state
    fsm_lower: process(clk, reset)
    begin
        if reset = '1' then
            -- TODO: Reset logic here
        elsif rising_edge(clk) then
            -- TODO: Set current state to next state
        end if;
   end process fsm_lower;
   
   --Actual logic
   fsm_upper: process(current_state, start)
        variable wsum  : integer;
   begin
        case current_state is
            when idle =>
                -- TODO: Reset all outputs, signals and variables in the idle state
                -- TODO: Start computation upon start signal
            when mult =>
                -- Neuron logic: Perform binary operation between inputs and weights
                if INPUT_BITS = 1 and WEIGHT_BITS = 1 then
                    -- TODO: Assign xnor_prod
                    -- TODO: Update state
                else
                    -- Multiplication of one input with one weight at a time
                    product <= to_integer(unsigned(input((INPUT_BITS * (index + 1) - 1) downto INPUT_BITS * index))) * to_integer(signed(weights(WEIGHT_BITS * (index + 1) - 1 downto WEIGHT_BITS * index)));
                    -- Go to state "sum"
                    next_state <= sum;
                end if;
            when sum =>
                -- Calculate the sum as in shown in the task description
                if INPUT_BITS = 1 then
                    -- TODO: Update wsum with xnor_prod
                else
                    -- Add current product to the weighted sum
                    wsum := wsum + product;
                    -- Increment input index
                    index <= index + 1;
                    -- Go to state "act" if done with inputs, else go to state "mult"
                    if index >= INPUT_WIDTH-1 then
                        next_state <= act;
                    else
                        next_state <= mult;
                    end if;
                end if;
            when act =>
                weighted_sum <= wsum;
                -- TODO: Activate when the weighted sum is equal or greather than THRESHOLD
                done <= '1';
        end case;
    end process fsm_upper;


end Behavioral;
